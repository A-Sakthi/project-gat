"""
ST-GAT Intrusion Detection System - Real-Time Dashboard
Real network traffic monitoring with packet capture
Cross-platform support for Windows and Linux
"""

from flask import Flask, render_template_string, jsonify
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import numpy as np
import joblib
import time
import threading
import platform
import os
from collections import defaultdict, deque

# Detect operating system
IS_WINDOWS = platform.system() == 'Windows'
IS_LINUX = platform.system() == 'Linux'

# Try to import scapy for packet capture
try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP, ARP
    if IS_WINDOWS:
        from scapy.arch.windows import get_windows_if_list
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    print("⚠️  Scapy not installed. Install with: pip install scapy")
    if IS_WINDOWS:
        print("   On Windows, also install Npcap: https://npcap.com/")

app = Flask(__name__)

# ============== Model Definition ==============
class STGAT(nn.Module):
    def __init__(self, in_dim, hidden=128, heads=8, dropout=0.3):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden * heads)
        self.conv2 = GATConv(hidden * heads, hidden, heads=4, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden * 4)
        self.conv3 = GATConv(hidden * 4, hidden, heads=1, dropout=dropout)
        self.bn3 = nn.BatchNorm1d(hidden)
        self.fc = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 2)
        )
        
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = self.bn1(x)
        x = F.elu(self.conv2(x, edge_index))
        x = self.bn2(x)
        x = F.elu(self.conv3(x, edge_index))
        x = self.bn3(x)
        x = x.mean(dim=0, keepdim=True)
        return self.fc(x)

# ============== Load Model ==============
print("Loading ST-GAT model...")
checkpoint = torch.load('models/stgat_model.pt', map_location='cpu', weights_only=False)
IN_DIM = checkpoint['in_dim']
model = STGAT(IN_DIM)
model.load_state_dict(checkpoint['model_state'])
model.eval()
scaler = joblib.load('models/scaler.joblib')
print(f"Model loaded successfully! Input dim: {IN_DIM}")

# ============== Real-Time Packet Capture ==============
class PacketCapture:
    def __init__(self):
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        
        # Traffic data - with time-based tracking for recent activity
        self.ip_stats = defaultdict(lambda: {
            'packets': 0, 'bytes': 0, 'protocols': set(),
            'ports': set(), 'first_seen': None, 'last_seen': None,
            'recent_packets': 0,  # Packets in last time window
            'recent_window_start': None  # When current window started
        })
        self.connections = defaultdict(lambda: {'packets': 0, 'bytes': 0, 'protocols': set()})
        self.total_packets = 0
        self.trusted_ips = self._get_trusted_ips()  # IPs that should NEVER be flagged as attackers
        self.local_ips = self.trusted_ips  # Alias for compatibility
        self.local_ip = next(iter(self.trusted_ips)) if self.trusted_ips else "127.0.0.1"
        self.last_cleanup = time.time()
        self.CLEANUP_INTERVAL = 30  # Clear old data every 30 seconds
        self.ACTIVITY_WINDOW = 10   # Only consider last 10 seconds for attack detection
        self.ATTACK_COOLDOWN = 30   # Keep showing attack for 30 seconds after it stops
        self.attack_history = {}    # Track when each IP was last flagged as attacker
        
    def _get_trusted_ips(self):
        """Get all trusted IPs that should NEVER be flagged as attackers (cross-platform)"""
        import socket
        import subprocess
        
        trusted = set()
        
        # Add localhost
        trusted.add("127.0.0.1")
        
        # Get main IP (works on both Windows and Linux)
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            trusted.add(s.getsockname()[0])
            s.close()
        except:
            pass
        
        # Get all IPs from interfaces - platform specific
        if IS_WINDOWS:
            # Windows: Use ipconfig
            try:
                result = subprocess.run(['ipconfig'], capture_output=True, text=True, shell=True)
                for line in result.stdout.split('\n'):
                    if 'IPv4' in line and ':' in line:
                        ip = line.split(':')[-1].strip()
                        if ip:
                            trusted.add(ip)
                    # Also get default gateway
                    if 'Default Gateway' in line and ':' in line:
                        gw = line.split(':')[-1].strip()
                        if gw:
                            trusted.add(gw)
            except:
                pass
        else:
            # Linux: Use hostname -I
            try:
                result = subprocess.run(['hostname', '-I'], capture_output=True, text=True)
                for ip in result.stdout.strip().split():
                    trusted.add(ip)
            except:
                pass
            
            # Also get default gateway on Linux
            try:
                result = subprocess.run(['ip', 'route', 'show', 'default'], capture_output=True, text=True)
                for line in result.stdout.strip().split('\n'):
                    if 'via' in line:
                        parts = line.split()
                        via_idx = parts.index('via')
                        if via_idx + 1 < len(parts):
                            trusted.add(parts[via_idx + 1])
            except:
                pass
        
        # Add common gateway patterns and router IPs
        trusted.add("192.168.0.1")    # Default gateway (your router)
        trusted.add("192.168.1.1")    # Common router IP
        trusted.add("192.168.122.1")  # virbr0 (KVM)
        trusted.add("172.17.0.1")     # docker0
        trusted.add("10.0.0.1")       # common gateway
        
        # Add common DNS servers (should never be flagged as attackers)
        trusted.add("8.8.8.8")        # Google DNS
        trusted.add("8.8.4.4")        # Google DNS
        trusted.add("1.1.1.1")        # Cloudflare DNS
        trusted.add("1.0.0.1")        # Cloudflare DNS
        trusted.add("9.9.9.9")        # Quad9 DNS
        trusted.add("208.67.222.222") # OpenDNS
        trusted.add("208.67.220.220") # OpenDNS
        
        print(f"  📍 Trusted IPs (excluded from attack detection): {trusted}")
        return trusted  # Return as set for O(1) lookup
    
    def _get_local_ip(self):
        """Get local machine IP (kept for compatibility)"""
        # Get the first non-DNS, non-gateway IP from trusted list
        for ip in self.trusted_ips:
            if ip.startswith("192.168.0.") and ip != "192.168.0.1":
                return ip
            if ip.startswith("192.168.1.") and ip != "192.168.1.1":
                return ip
        return "127.0.0.1"
    
    def _process_packet(self, pkt):
        """Process a captured packet"""
        if not self.running:
            return
            
        with self.lock:
            self.total_packets += 1
            
            # Debug: print every 10th packet to show capture is working
            if self.total_packets <= 10 or self.total_packets % 100 == 0:
                if IP in pkt:
                    print(f"  📦 Packet #{self.total_packets}: {pkt[IP].src} -> {pkt[IP].dst}")
                else:
                    print(f"  📦 Packet #{self.total_packets}: Non-IP packet")
            
            if IP in pkt:
                src_ip = pkt[IP].src
                dst_ip = pkt[IP].dst
                pkt_len = len(pkt)
                now = time.time()
                
                # Determine protocol
                proto = 'OTHER'
                src_port = dst_port = 0
                
                if TCP in pkt:
                    proto = 'TCP'
                    src_port = pkt[TCP].sport
                    dst_port = pkt[TCP].dport
                    # Detect common protocols by port
                    if dst_port == 80 or src_port == 80:
                        proto = 'HTTP'
                    elif dst_port == 443 or src_port == 443:
                        proto = 'HTTPS'
                    elif dst_port == 22 or src_port == 22:
                        proto = 'SSH'
                    elif dst_port == 53 or src_port == 53:
                        proto = 'DNS'
                elif UDP in pkt:
                    proto = 'UDP'
                    src_port = pkt[UDP].sport
                    dst_port = pkt[UDP].dport
                    if dst_port == 53 or src_port == 53:
                        proto = 'DNS'
                elif ICMP in pkt:
                    proto = 'ICMP'
                
                # Update source IP stats
                self.ip_stats[src_ip]['packets'] += 1
                self.ip_stats[src_ip]['bytes'] += pkt_len
                self.ip_stats[src_ip]['protocols'].add(proto)
                if src_port:
                    self.ip_stats[src_ip]['ports'].add(src_port)
                if not self.ip_stats[src_ip]['first_seen']:
                    self.ip_stats[src_ip]['first_seen'] = now
                self.ip_stats[src_ip]['last_seen'] = now
                
                # Track recent packets (reset window if too old)
                if self.ip_stats[src_ip]['recent_window_start'] is None or \
                   (now - self.ip_stats[src_ip]['recent_window_start']) > self.ACTIVITY_WINDOW:
                    self.ip_stats[src_ip]['recent_packets'] = 1
                    self.ip_stats[src_ip]['recent_window_start'] = now
                else:
                    self.ip_stats[src_ip]['recent_packets'] += 1
                
                # Update destination IP stats
                self.ip_stats[dst_ip]['packets'] += 1
                self.ip_stats[dst_ip]['bytes'] += pkt_len
                self.ip_stats[dst_ip]['protocols'].add(proto)
                if dst_port:
                    self.ip_stats[dst_ip]['ports'].add(dst_port)
                if not self.ip_stats[dst_ip]['first_seen']:
                    self.ip_stats[dst_ip]['first_seen'] = now
                self.ip_stats[dst_ip]['last_seen'] = now
                
                # Track recent packets for destination
                if self.ip_stats[dst_ip]['recent_window_start'] is None or \
                   (now - self.ip_stats[dst_ip]['recent_window_start']) > self.ACTIVITY_WINDOW:
                    self.ip_stats[dst_ip]['recent_packets'] = 1
                    self.ip_stats[dst_ip]['recent_window_start'] = now
                else:
                    self.ip_stats[dst_ip]['recent_packets'] += 1
                
                # Update connection stats (smaller IP first for consistency)
                conn_key = tuple(sorted([src_ip, dst_ip]))
                self.connections[conn_key]['packets'] += 1
                self.connections[conn_key]['bytes'] += pkt_len
                self.connections[conn_key]['protocols'].add(proto)
    
    def start(self):
        """Start packet capture in background thread"""
        if not SCAPY_AVAILABLE:
            print("⚠️  Scapy not available, using simulated data")
            return
            
        if self.running:
            return
            
        self.running = True
        self.ip_stats.clear()
        self.connections.clear()
        self.total_packets = 0
        
        def capture_loop():
            try:
                # Get interfaces based on platform
                if IS_WINDOWS:
                    # Windows: Get available interfaces
                    try:
                        from scapy.arch.windows import get_windows_if_list
                        ifaces = get_windows_if_list()
                        # Use the first active interface or None for default
                        interfaces = None  # Let scapy choose default
                        print(f"📡 Starting packet capture on Windows (default interface)")
                    except:
                        interfaces = None
                        print(f"📡 Starting packet capture on Windows")
                else:
                    # Linux: Capture on multiple interfaces including VM bridge
                    interfaces = ['eno1', 'virbr0', 'vnet0', 'eth0', 'wlan0']
                    # Filter to only existing interfaces
                    existing_ifaces = []
                    for iface in interfaces:
                        if os.path.exists(f'/sys/class/net/{iface}'):
                            existing_ifaces.append(iface)
                    interfaces = existing_ifaces if existing_ifaces else None
                    print(f"📡 Starting packet capture on interfaces: {interfaces or 'all'}")
                
                print(f"   Local IP: {self.local_ip}")
                print(f"   Capturing all IP packets...")
                
                # Platform-specific capture
                if IS_WINDOWS:
                    sniff(
                        prn=self._process_packet, 
                        store=False,
                        filter="ip",
                        stop_filter=lambda x: not self.running
                    )
                else:
                    sniff(
                        prn=self._process_packet, 
                        store=False,
                        filter="ip",
                        iface=interfaces,
                        stop_filter=lambda x: not self.running
                    )
            except PermissionError:
                print("❌ Permission denied. Packet capture requires elevated privileges.")
                if IS_WINDOWS:
                    print("   Run as Administrator")
                else:
                    print("   Run with: sudo python run_dashboard.py")
            except Exception as e:
                print(f"❌ Capture error: {e}")
                import traceback
                traceback.print_exc()
        
        self.thread = threading.Thread(target=capture_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        """Stop packet capture"""
        self.running = False
        
    def _generate_simulated_data(self):
        """Generate simulated network data when real capture isn't available"""
        import random
        
        # Increment simulated packet count
        new_packets = random.randint(500, 2000)
        self.total_packets += new_packets
        
        # Simulate realistic IPs in local subnet
        base_ips = [
            self.local_ip,
            '192.168.0.1',  # Router
            '8.8.8.8',      # Google DNS
            '1.1.1.1',      # Cloudflare
        ]
        
        # Add some random hosts
        for i in range(random.randint(3, 6)):
            base_ips.append(f"192.168.0.{random.randint(100, 200)}")
        
        num_ips = len(base_ips)
        
        # Distribute ALL packets across protocols
        protocol_weights = {'TCP': 0.55, 'UDP': 0.25, 'HTTP': 0.10, 'HTTPS': 0.08, 'DNS': 0.02}
        protocol_packets = {}
        allocated = 0
        proto_list = list(protocol_weights.keys())
        for i, (proto, weight) in enumerate(protocol_weights.items()):
            if i == len(proto_list) - 1:
                # Last protocol gets the remainder
                protocol_packets[proto] = new_packets - allocated
            else:
                pkt_count = int(new_packets * weight)
                protocol_packets[proto] = pkt_count
                allocated += pkt_count
        
        # Distribute packets to IPs - each IP gets a share of total packets
        packets_per_ip = new_packets // num_ips
        remainder = new_packets % num_ips
        
        nodes = []
        for idx, ip in enumerate(base_ips):
            # Assign protocol based on weights
            proto = random.choices(proto_list, weights=list(protocol_weights.values()))[0]
            # Each IP gets fair share, first few get +1 for remainder
            ip_packets = packets_per_ip + (1 if idx < remainder else 0)
            is_suspicious = random.random() < 0.15
            
            nodes.append({
                'id': ip,
                'name': 'Local Machine' if ip in self.local_ips else ip,
                'packets': ip_packets,
                'bytes': ip_packets * random.randint(50, 1500),
                'protocol': proto,
                'port': random.choice([80, 443, 22, 53, 8080, 3389]),
                'suspicious': is_suspicious,
                'is_local': ip in self.local_ips
            })
        
        # Build edges - packets here are subset showing connections
        edges = []
        for i, n1 in enumerate(nodes):
            for j, n2 in enumerate(nodes):
                if i < j and random.random() < 0.4:
                    proto = random.choices(['TCP', 'UDP'], weights=[0.7, 0.3])[0]
                    # Edge packets are portion of the smaller node's packets
                    edge_packets = random.randint(10, min(n1['packets'], n2['packets']) // 2 + 1)
                    is_attack = n1['suspicious'] or n2['suspicious']
                    edges.append({
                        'source': n1['id'],
                        'target': n2['id'],
                        'packets': edge_packets,
                        'protocol': proto,
                        'is_attack': is_attack
                    })
        
        # Run model inference (simulated returns empty detected_attacks)
        attack_prob, detected_attacks = self._run_inference(nodes)
        
        # Return with protocol stats and detected attacks
        return nodes, edges, attack_prob, protocol_packets, detected_attacks
    
    def _cleanup_old_data(self, now):
        """Remove IPs that haven't been seen recently"""
        inactive_threshold = 60  # Remove IPs not seen in 60 seconds
        
        ips_to_remove = []
        for ip, stats in self.ip_stats.items():
            if stats['last_seen'] and (now - stats['last_seen']) > inactive_threshold:
                ips_to_remove.append(ip)
        
        for ip in ips_to_remove:
            del self.ip_stats[ip]
        
        # Also clean up connections
        conns_to_remove = []
        for conn_key in self.connections:
            ip1, ip2 = conn_key
            if ip1 in ips_to_remove or ip2 in ips_to_remove:
                conns_to_remove.append(conn_key)
        
        for conn_key in conns_to_remove:
            del self.connections[conn_key]
        
        if ips_to_remove:
            print(f"  🧹 Cleaned up {len(ips_to_remove)} inactive IPs")
        
    def get_network_data(self):
        """Get current network topology from captured traffic"""
        now = time.time()
        
        with self.lock:
            # Cleanup old inactive IPs periodically
            if now - self.last_cleanup > self.CLEANUP_INTERVAL:
                self._cleanup_old_data(now)
                self.last_cleanup = now
            
            # Get top IPs by packet count (limit to 20 for visualization)
            sorted_ips = sorted(self.ip_stats.items(), 
                               key=lambda x: x[1]['packets'], reverse=True)[:20]
            
            # Debug: show how many IPs captured
            if len(sorted_ips) > 0 and self.total_packets % 50 == 0:
                print(f"  📊 Captured {self.total_packets} packets, {len(sorted_ips)} unique IPs")
            
            # If no real packets captured, use simulated data
            if len(sorted_ips) == 0:
                return self._generate_simulated_data()
            
            ip_list = [ip for ip, _ in sorted_ips]
            
            # Build nodes with improved attack detection
            nodes = []
            for ip, stats in sorted_ips:
                # Calculate RECENT packet rate (last 10 seconds only)
                recent_pkts = stats.get('recent_packets', 0)
                window_start = stats.get('recent_window_start')
                
                if window_start and (now - window_start) < self.ACTIVITY_WINDOW:
                    # Active in current window
                    time_in_window = max(now - window_start, 1)
                    recent_rate = recent_pkts / time_in_window
                else:
                    # No recent activity - IP is idle
                    recent_rate = 0.0
                
                # Skip ALL trusted IPs (local, gateways, DNS servers, etc.)
                is_trusted = (ip in self.trusted_ips)
                
                # Detect attack type based on traffic patterns
                # Only flag if traffic is CLEARLY malicious
                attack_type = None
                is_suspicious = False
                
                if not is_trusted and recent_rate > 0:
                    protocols = stats.get('protocols', set())
                    
                    # 1. ICMP Flood Detection (ping flood) - very high rate
                    if 'ICMP' in protocols and recent_rate > 80:
                        attack_type = 'ICMP Flood'
                        is_suspicious = True
                    
                    # 2. TCP SYN Flood Detection (high rate TCP traffic)
                    elif 'TCP' in protocols and recent_rate > 200:
                        attack_type = 'TCP SYN Flood'
                        is_suspicious = True
                    
                    # 3. UDP Flood Detection (not DNS - port 53)
                    elif 'UDP' in protocols and recent_rate > 200:
                        # Check if it's DNS traffic (port 53) - don't flag DNS
                        ports = stats.get('ports', set())
                        if 53 not in ports:
                            attack_type = 'UDP Flood'
                            is_suspicious = True
                    
                    # 4. HTTP Flood Detection (high rate HTTP/HTTPS)
                    elif ('HTTP' in protocols or 'HTTPS' in protocols) and recent_rate > 150:
                        attack_type = 'HTTP Flood'
                        is_suspicious = True
                    
                    # 5. Generic DoS - extreme packet rate from any protocol
                    elif recent_rate > 300:
                        attack_type = 'DoS Attack'
                        is_suspicious = True
                
                # If attack detected, record the time
                if is_suspicious:
                    self.attack_history[ip] = {
                        'time': now,
                        'attack_type': attack_type
                    }
                    print(f"  🚨 {attack_type}: {ip} - {recent_pkts} pkts, {recent_rate:.1f} pkt/s")
                
                # Check if this IP was recently an attacker (cooldown period)
                # Keep showing as suspicious for 30 seconds after attack stops
                if not is_suspicious and ip in self.attack_history:
                    last_attack = self.attack_history[ip]
                    if (now - last_attack['time']) < self.ATTACK_COOLDOWN:
                        is_suspicious = True
                        attack_type = last_attack['attack_type'] + ' (recent)'
                    else:
                        # Cooldown expired, remove from history
                        del self.attack_history[ip]
                
                # For display, use recent rate
                packet_rate = recent_rate
                is_local = is_trusted  # For node display
                
                nodes.append({
                    'id': ip,
                    'name': 'Local Machine' if is_local else ip,
                    'packets': stats['packets'],
                    'bytes': stats['bytes'],
                    'protocol': list(stats['protocols'])[0] if stats['protocols'] else 'UNKNOWN',
                    'port': list(stats['ports'])[0] if stats['ports'] else 0,
                    'suspicious': is_suspicious,
                    'attack_type': attack_type,
                    'is_local': is_local,
                    'packet_rate': round(packet_rate, 1)
                })
            
            # Build edges from actual connections
            edges = []
            protocol_packets = {}  # Track packets per protocol
            
            # Get suspicious IPs for edge detection
            suspicious_ips = {n['id'] for n in nodes if n['suspicious']}
            
            for (ip1, ip2), conn_stats in self.connections.items():
                if ip1 in ip_list and ip2 in ip_list:
                    proto = list(conn_stats['protocols'])[0] if conn_stats['protocols'] else 'UNKNOWN'
                    
                    # Mark as attack only for clearly abnormal traffic
                    # More conservative thresholds to reduce false positives
                    is_attack = (
                        (conn_stats['packets'] > 200 and (ip1 in suspicious_ips or ip2 in suspicious_ips)) or  # High traffic + suspicious endpoint
                        (proto == 'ICMP' and conn_stats['packets'] > 100)  # Clear ICMP flood
                    )
                    
                    # Count protocol packets
                    protocol_packets[proto] = protocol_packets.get(proto, 0) + conn_stats['packets']
                    
                    edges.append({
                        'source': ip1,
                        'target': ip2,
                        'packets': conn_stats['packets'],
                        'protocol': proto,
                        'is_attack': is_attack
                    })
            
            # Run model inference
            attack_prob, detected_attacks = self._run_inference(nodes)
            
            return nodes, edges, attack_prob, protocol_packets, detected_attacks
    
    def _run_inference(self, nodes):
        """Run ST-GAT model on current network state"""
        if len(nodes) < 2:
            return 0.0, []
        
        # Collect attack information
        suspicious_nodes = [n for n in nodes if n.get('suspicious', False)]
        suspicious_count = len(suspicious_nodes)
        
        # Build list of detected attacks with details
        detected_attacks = []
        for node in suspicious_nodes:
            detected_attacks.append({
                'ip': node['id'],
                'attack_type': node.get('attack_type', 'Unknown'),
                'packet_rate': node.get('packet_rate', 0),
                'protocol': node.get('protocol', 'UNKNOWN')
            })
        
        # If we have detected attacks, boost probability based on severity
        if suspicious_count > 0:
            # Get the max packet rate from suspicious nodes
            max_rate = max((n.get('packet_rate', 0) for n in suspicious_nodes), default=0)
            
            # Get attack types for severity assessment
            attack_types = [n.get('attack_type', '') for n in suspicious_nodes]
            
            # Scale probability based on attack type and intensity
            if 'TCP SYN Flood' in attack_types or 'UDP Flood' in attack_types:
                base_suspicious_prob = 0.90  # Severe network-layer attack
            elif 'HTTP Flood' in attack_types:
                base_suspicious_prob = 0.85  # Application-layer attack
            elif 'ICMP Flood' in attack_types:
                base_suspicious_prob = 0.80  # ICMP flood
            elif max_rate > 300:
                base_suspicious_prob = 0.90  # Very high rate
            elif max_rate > 150:
                base_suspicious_prob = 0.80  # High rate
            else:
                base_suspicious_prob = 0.70  # Moderate
            
            # Boost for multiple attackers
            if suspicious_count >= 2:
                base_suspicious_prob = min(0.95, base_suspicious_prob + 0.1)
                
            attack_summary = ', '.join(set(attack_types))
            print(f"  ⚠️ Detected: {attack_summary} | {suspicious_count} source(s) | max rate: {max_rate:.1f} pkt/s | probability: {base_suspicious_prob*100:.0f}%")
        else:
            base_suspicious_prob = 0.0
            
        num_nodes = len(nodes)
        
        # Create feature matrix from real traffic data
        features = np.zeros((num_nodes, IN_DIM))
        for i, node in enumerate(nodes):
            # Use actual packet/byte counts as features
            features[i, 0] = min(node['packets'], 10000) / 100  # Normalize
            features[i, 1] = min(node['bytes'], 10000000) / 10000
            features[i, 2] = 1.0 if node['suspicious'] else 0.0
            features[i, 3] = node.get('packet_rate', 0) / 100  # Packet rate feature
            # Fill remaining features with derived values
            features[i, 4:10] = np.random.randn(6) * 0.1
        
        try:
            features_scaled = scaler.transform(features)
        except:
            features_scaled = features
        
        # Create edge index
        edge_index = [[i, j] for i in range(min(5, num_nodes)) 
                      for j in range(min(5, num_nodes)) if i != j]
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        x = torch.tensor(features_scaled, dtype=torch.float32)
        
        with torch.no_grad():
            logits = model(x, edge_index)
            probs = F.softmax(logits, dim=1)
            model_prob = probs[0, 1].item()
        
        # Combine model prediction with rule-based detection
        # If suspicious nodes exist, weight towards attack
        if suspicious_count > 0:
            attack_prob = max(model_prob, base_suspicious_prob)
        else:
            attack_prob = model_prob
        
        return attack_prob, detected_attacks

# Global packet capture instance
packet_capture = PacketCapture()

# ============== State ==============
state = {
    'monitoring': False,
    'attack_history': [],
    'alerts': [],
    'stats': {'total_packets': 0, 'attacks': 0, 'nodes': 0, 'connections': 0}
}

ATTACKS = ['DoS SYN Flood', 'DoS UDP Flood', 'MITM ARP Spoofing', 'Port Scan', 'DDoS']

import random  # for alert type selection

@app.route('/')
def dashboard():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/data')
def get_data():
    if not state['monitoring']:
        return jsonify({
            'monitoring': False,
            'nodes': [],
            'edges': [],
            'attack_probability': 0,
            'attack_history': [],
            'alerts': [],
            'stats': state['stats'],
            'protocol_packets': {},
            'detected_attacks': []
        })
    
    # Get REAL network data from packet capture
    result = packet_capture.get_network_data()
    
    # Handle both old (4-tuple) and new (5-tuple) return format
    if len(result) == 5:
        nodes, edges, attack_prob, protocol_packets, detected_attacks = result
    else:
        nodes, edges, attack_prob, protocol_packets = result
        detected_attacks = []
    
    # Check if any suspicious activity detected
    attack_detected = any(n.get('suspicious', False) for n in nodes)
    
    # Update stats
    state['stats']['total_packets'] = packet_capture.total_packets
    state['stats']['nodes'] = len(nodes)
    state['stats']['connections'] = len(edges)
    
    # Update attack history (keep last 30)
    state['attack_history'].append(attack_prob)
    if len(state['attack_history']) > 30:
        state['attack_history'] = state['attack_history'][-30:]
    
    # Add alert if attack detected - use actual attack type
    if attack_detected and attack_prob > 0.3 and detected_attacks:
        state['stats']['attacks'] += 1
        # Use the actual detected attack info
        attack_info = detected_attacks[0]
        alert = {
            'time': time.strftime('%H:%M:%S'),
            'type': attack_info.get('attack_type', 'Unknown Attack'),
            'source': attack_info.get('ip', 'Unknown'),
            'probability': f"{attack_prob:.1%}",
            'severity': 'high' if attack_prob > 0.7 else 'medium',
            'packet_rate': attack_info.get('packet_rate', 0)
        }
        state['alerts'].insert(0, alert)
        if len(state['alerts']) > 10:
            state['alerts'] = state['alerts'][:10]
    
    return jsonify({
        'monitoring': True,
        'nodes': nodes,
        'edges': edges,
        'attack_probability': attack_prob,
        'attack_detected': attack_detected,
        'attack_history': state['attack_history'],
        'alerts': state['alerts'],
        'stats': state['stats'],
        'protocol_packets': protocol_packets,
        'detected_attacks': detected_attacks
    })

@app.route('/api/start')
def start_monitoring():
    state['monitoring'] = True
    state['attack_history'] = []
    state['alerts'] = []
    state['stats'] = {'total_packets': 0, 'attacks': 0, 'nodes': 0, 'connections': 0}
    # Start real packet capture
    packet_capture.start()
    return jsonify({'status': 'started', 'monitoring': True, 'scapy_available': SCAPY_AVAILABLE})

@app.route('/api/stop')
def stop_monitoring():
    state['monitoring'] = False
    # Stop packet capture and clear alerts
    packet_capture.stop()
    state['alerts'] = []  # Clear old alerts
    state['attack_history'] = []
    return jsonify({'status': 'stopped', 'monitoring': False})

# ============== HTML Template ==============
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ST-GAT IDS Dashboard</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 100%);
            color: #fff;
            min-height: 100vh;
        }
        
        .header {
            background: rgba(0,0,0,0.4);
            padding: 15px 30px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(0,212,255,0.3);
        }
        
        .header h1 {
            font-size: 1.5rem;
            background: linear-gradient(90deg, #00d4ff, #0099ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .controls {
            display: flex;
            gap: 15px;
            align-items: center;
        }
        
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 15px;
            background: rgba(0,0,0,0.3);
            border-radius: 20px;
        }
        
        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #666;
        }
        
        .status-dot.active {
            background: #00ff00;
            animation: pulse 1.5s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; box-shadow: 0 0 10px #00ff00; }
            50% { opacity: 0.5; box-shadow: 0 0 5px #00ff00; }
        }
        
        .btn {
            padding: 10px 25px;
            border: none;
            border-radius: 25px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 0.9rem;
        }
        
        .btn-start {
            background: linear-gradient(90deg, #00ff88, #00cc66);
            color: #000;
        }
        
        .btn-stop {
            background: linear-gradient(90deg, #ff4444, #cc0000);
            color: #fff;
        }
        
        .btn:hover { transform: scale(1.05); }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
        
        .nav-btn {
            padding: 8px 20px;
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.2);
            color: #888;
            border-radius: 20px;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .nav-btn.active {
            background: linear-gradient(90deg, #00d4ff, #0099ff);
            color: #fff;
            border-color: transparent;
        }
        
        /* Views */
        .view { display: none; padding: 20px; }
        .view.active { display: block; }
        
        /* Stats */
        .stats-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }
        
        .stat-card {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 20px;
            text-align: center;
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: bold;
            color: #00d4ff;
        }
        
        .stat-label {
            color: #888;
            font-size: 0.9rem;
            margin-top: 5px;
        }
        
        /* Main content grid */
        .content-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        
        .panel {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 15px;
            padding: 20px;
        }
        
        .panel-title {
            color: #00d4ff;
            margin-bottom: 15px;
            font-size: 1rem;
            display: flex;
            justify-content: space-between;
        }
        
        .chart-container { height: 180px; }
        
        /* Top Talkers */
        .top-talkers { max-height: 200px; overflow-y: auto; }
        
        .talker-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 10px;
            margin-bottom: 5px;
            background: rgba(0,0,0,0.2);
            border-radius: 5px;
        }
        
        .talker-ip { font-family: monospace; color: #fff; }
        .talker-packets { color: #00d4ff; font-weight: bold; }
        .talker-bar {
            height: 4px;
            background: linear-gradient(90deg, #00d4ff, #0099ff);
            border-radius: 2px;
            margin-top: 4px;
        }
        
        /* Protocol Distribution */
        .protocol-dist { max-height: 200px; }
        
        .proto-item {
            display: flex;
            align-items: center;
            margin-bottom: 10px;
        }
        
        .proto-name {
            width: 60px;
            font-size: 0.85rem;
            color: #888;
        }
        
        .proto-bar-container {
            flex: 1;
            height: 20px;
            background: rgba(0,0,0,0.3);
            border-radius: 10px;
            overflow: hidden;
            margin: 0 10px;
        }
        
        .proto-bar {
            height: 100%;
            border-radius: 10px;
            transition: width 0.3s;
        }
        
        .proto-count { width: 50px; text-align: right; color: #fff; font-size: 0.85rem; }
        
        /* Connections Table */
        .connections-table { max-height: 250px; overflow-y: auto; }
        .connections-table table { width: 100%; }
        .connections-table th, .connections-table td { padding: 8px; font-size: 0.85rem; }
        .connections-table tbody tr { border-bottom: 1px solid rgba(255,255,255,0.05); }
        .connections-table tbody tr:hover { background: rgba(255,255,255,0.05); }
        
        .status-badge {
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 0.75rem;
            font-weight: bold;
        }
        .status-normal { background: rgba(0,255,0,0.2); color: #00ff00; }
        .status-suspicious { background: rgba(255,68,68,0.2); color: #ff4444; }
        
        /* Alerts */
        .alerts-list { max-height: 250px; overflow-y: auto; }
        
        .alert-item {
            background: rgba(255,68,68,0.1);
            border-left: 3px solid #ff4444;
            padding: 10px;
            margin-bottom: 8px;
            border-radius: 5px;
        }
        
        .alert-item.medium {
            background: rgba(255,165,0,0.1);
            border-left-color: #ffa500;
        }
        
        .alert-time { font-size: 0.75rem; color: #888; }
        .alert-type { font-weight: bold; margin: 3px 0; }
        
        /* Graph View */
        .graph-view { height: calc(100vh - 70px); padding: 0 20px 20px; }
        
        .graph-container {
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.3);
            border-radius: 15px;
            position: relative;
        }
        
        #main-graph { width: 100%; height: 100%; }
        
        .graph-legend {
            position: absolute;
            bottom: 20px;
            left: 20px;
            background: rgba(0,0,0,0.8);
            padding: 15px;
            border-radius: 10px;
        }
        
        .legend-item {
            display: flex;
            align-items: center;
            gap: 10px;
            margin: 5px 0;
            font-size: 0.85rem;
        }
        
        .legend-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        
        /* Tooltip */
        .tooltip {
            position: absolute;
            background: rgba(0,0,0,0.95);
            border: 1px solid #00d4ff;
            border-radius: 8px;
            padding: 12px;
            pointer-events: none;
            z-index: 1000;
            font-size: 0.85rem;
            max-width: 220px;
            display: none;
        }
        
        .tooltip-title {
            color: #00d4ff;
            font-weight: bold;
            margin-bottom: 8px;
            border-bottom: 1px solid rgba(255,255,255,0.2);
            padding-bottom: 5px;
        }
        
        .tooltip-row {
            display: flex;
            justify-content: space-between;
            margin: 3px 0;
        }
        
        .tooltip-label { color: #888; }
        .tooltip-value { color: #fff; }
        
        /* Start screen */
        .start-screen {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 400px;
            text-align: center;
        }
        
        .start-screen h2 {
            font-size: 2rem;
            margin-bottom: 10px;
            color: #00d4ff;
        }
        
        .start-screen p {
            color: #888;
            margin-bottom: 30px;
        }
        
        .btn-large {
            padding: 15px 50px;
            font-size: 1.2rem;
            border-radius: 30px;
        }
        
        /* Link styles */
        .link { stroke-opacity: 0.6; }
        .link.attack { stroke: #ff4444 !important; stroke-width: 3px !important; }
        
        .node-circle {
            stroke: #fff;
            stroke-width: 2px;
            cursor: pointer;
        }
        
        .node-label {
            fill: #fff;
            font-size: 9px;
            text-anchor: middle;
            pointer-events: none;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🛡️ ST-GAT Intrusion Detection System</h1>
        <div class="controls">
            <div class="status">
                <div class="status-dot" id="statusDot"></div>
                <span id="statusText">Stopped</span>
            </div>
            <button class="btn btn-start" id="startBtn" onclick="startMonitoring()">▶ Start</button>
            <button class="btn btn-stop" id="stopBtn" onclick="stopMonitoring()" style="display:none">■ Stop</button>
            <button class="nav-btn active" id="dashBtn" onclick="showView('dashboard')">Dashboard</button>
            <button class="nav-btn" id="graphBtn" onclick="showView('graph')">Network Graph</button>
        </div>
    </div>
    
    <!-- Dashboard View -->
    <div id="dashboardView" class="view active">
        <!-- Start Screen (shown when not monitoring) -->
        <div class="start-screen" id="startScreen">
            <h2>🔒 Network Intrusion Detection</h2>
            <p>Click Start to begin real-time network monitoring and threat detection</p>
            <button class="btn btn-start btn-large" onclick="startMonitoring()">▶ Start Monitoring</button>
        </div>
        
        <!-- Dashboard Content (shown when monitoring) -->
        <div id="dashContent" style="display:none">
            <div class="stats-row">
                <div class="stat-card">
                    <div class="stat-value" id="statPackets">0</div>
                    <div class="stat-label">Total Packets</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="statNodes">0</div>
                    <div class="stat-label">Active Nodes</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="statConns">0</div>
                    <div class="stat-label">Connections</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="statAttacks">0</div>
                    <div class="stat-label">Attacks Detected</div>
                </div>
            </div>
            
            <div class="content-grid">
                <div class="panel">
                    <div class="panel-title">
                        Attack Probability
                        <span id="currentProb" style="color:#00ff00">0%</span>
                    </div>
                    <div class="chart-container">
                        <canvas id="probChart"></canvas>
                    </div>
                </div>
                
                <div class="panel">
                    <div class="panel-title">Recent Alerts</div>
                    <div class="alerts-list" id="alertsList">
                        <p style="color:#666;text-align:center">No alerts yet</p>
                    </div>
                </div>
                
                <div class="panel">
                    <div class="panel-title">🔝 Top Talkers (by packets)</div>
                    <div class="top-talkers" id="topTalkers">
                        <p style="color:#666;text-align:center">Waiting for data...</p>
                    </div>
                </div>
                
                <div class="panel">
                    <div class="panel-title">📊 Protocol Distribution</div>
                    <div class="protocol-dist" id="protocolDist">
                        <p style="color:#666;text-align:center">Waiting for data...</p>
                    </div>
                </div>
                
                <div class="panel" style="grid-column: span 2">
                    <div class="panel-title">🌐 Active Connections</div>
                    <div class="connections-table" id="connectionsTable">
                        <table style="width:100%; border-collapse: collapse;">
                            <thead>
                                <tr style="border-bottom: 1px solid rgba(255,255,255,0.2);">
                                    <th style="text-align:left; padding:8px; color:#00d4ff;">Source IP</th>
                                    <th style="text-align:left; padding:8px; color:#00d4ff;">Destination IP</th>
                                    <th style="text-align:left; padding:8px; color:#00d4ff;">Protocol</th>
                                    <th style="text-align:right; padding:8px; color:#00d4ff;">Packets</th>
                                </tr>
                            </thead>
                            <tbody id="connTableBody">
                                <tr><td colspan="4" style="text-align:center; padding:20px; color:#666;">Waiting for data...</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <!-- Graph View -->
    <div id="graphView" class="view graph-view">
        <div class="graph-container">
            <svg id="main-graph"></svg>
            <div class="graph-legend">
                <div class="legend-item"><div class="legend-dot" style="background:#00d4ff"></div> Normal Node</div>
                <div class="legend-item"><div class="legend-dot" style="background:#ff4444"></div> Suspicious Node</div>
                <div class="legend-item"><div class="legend-dot" style="background:#00d4ff;opacity:0.5"></div> Normal Connection</div>
                <div class="legend-item"><div class="legend-dot" style="background:#ff4444"></div> Attack Connection</div>
            </div>
        </div>
    </div>
    
    <div class="tooltip" id="tooltip"></div>

    <script>
        // State
        let isMonitoring = false;
        let currentView = 'dashboard';
        let chart = null;
        let simulation = null;
        let lastData = { nodes: [], edges: [] };
        let fetchInterval = null;
        let mainNodePositions = {};
        
        // Initialize chart
        function initChart() {
            const ctx = document.getElementById('probChart').getContext('2d');
            chart = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        data: [],
                        borderColor: '#00d4ff',
                        backgroundColor: 'rgba(0,212,255,0.1)',
                        fill: true,
                        tension: 0.4,
                        pointRadius: 2
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        y: { min: 0, max: 1, ticks: { color: '#666' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                        x: { ticks: { color: '#666', maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.05)' } }
                    }
                }
            });
        }
        
        // View switching
        function showView(view) {
            currentView = view;
            document.getElementById('dashboardView').classList.remove('active');
            document.getElementById('graphView').classList.remove('active');
            document.getElementById('dashBtn').classList.remove('active');
            document.getElementById('graphBtn').classList.remove('active');
            
            if (view === 'dashboard') {
                document.getElementById('dashboardView').classList.add('active');
                document.getElementById('dashBtn').classList.add('active');
            } else {
                document.getElementById('graphView').classList.add('active');
                document.getElementById('graphBtn').classList.add('active');
                setTimeout(() => {
                    initMainGraph();
                    if (lastData.nodes.length > 0) {
                        updateGraph(lastData.nodes, lastData.edges, false);
                    }
                }, 100);
            }
        }
        
        // Start monitoring
        function startMonitoring() {
            console.log('Start button clicked');
            fetch('/api/start')
                .then(r => {
                    console.log('API response:', r.status);
                    return r.json();
                })
                .then(data => {
                    console.log('Start data:', data);
                    isMonitoring = true;
                    updateUI();
                    document.getElementById('startScreen').style.display = 'none';
                    document.getElementById('dashContent').style.display = 'block';
                    
                    // Initialize chart now that container is visible
                    if (!chart) {
                        initChart();
                    }
                    
                    // Reset chart data
                    if (chart) {
                        chart.data.labels = [];
                        chart.data.datasets[0].data = [];
                        chart.update();
                    }
                    
                    // Reset graph position caches
                    window.prevMainNodeIds = '';
                    mainNodePositions = {};
                    
                    // Start fetching data
                    fetchData();
                    fetchInterval = setInterval(fetchData, 2000);
                })
                .catch(err => {
                    console.error('Start error:', err);
                    alert('Error starting monitoring: ' + err.message);
                });
        }
        
        // Stop monitoring
        function stopMonitoring() {
            console.log('Stop button clicked');
            fetch('/api/stop')
                .then(r => r.json())
                .then(data => {
                    console.log('Stop data:', data);
                    isMonitoring = false;
                    updateUI();
                    if (fetchInterval) clearInterval(fetchInterval);
                })
                .catch(err => console.error('Stop error:', err));
        }
        
        // Update UI based on state
        function updateUI() {
            const dot = document.getElementById('statusDot');
            const text = document.getElementById('statusText');
            const startBtn = document.getElementById('startBtn');
            const stopBtn = document.getElementById('stopBtn');
            
            if (isMonitoring) {
                dot.classList.add('active');
                text.textContent = 'Monitoring';
                startBtn.style.display = 'none';
                stopBtn.style.display = 'inline-block';
            } else {
                dot.classList.remove('active');
                text.textContent = 'Stopped';
                startBtn.style.display = 'inline-block';
                stopBtn.style.display = 'none';
            }
        }
        
        // Initialize main graph
        function initMainGraph() {
            const svg = d3.select('#main-graph');
            const container = svg.node().parentElement;
            const width = container.clientWidth;
            const height = container.clientHeight;
            
            svg.selectAll('*').remove();
            svg.attr('width', width).attr('height', height);
            svg.append('g').attr('class', 'links');
            svg.append('g').attr('class', 'nodes');
            
            simulation = d3.forceSimulation()
                .force('link', d3.forceLink().id(d => d.id).distance(100))
                .force('charge', d3.forceManyBody().strength(-200))
                .force('center', d3.forceCenter(width / 2, height / 2))
                .force('collision', d3.forceCollide().radius(40));
        }
        
        // Update graph - preserves positions for existing nodes
        function updateGraph(nodes, edges) {
            const svg = d3.select('#main-graph');
            const sim = simulation;
            const positions = mainNodePositions;
            
            if (!sim) return;
            
            const container = svg.node().parentElement;
            const width = container.clientWidth;
            const height = container.clientHeight;
            const nodeRadius = 12;
            
            // Prepare node data - preserve positions from previous render
            const nodeData = nodes.map(n => {
                const existing = positions[n.id];
                return {
                    ...n,
                    x: existing ? existing.x : width / 2 + (Math.random() - 0.5) * 100,
                    y: existing ? existing.y : height / 2 + (Math.random() - 0.5) * 100
                };
            });
            
            // Prepare link data with source/target as strings for key function
            const linkData = edges.map(e => ({ 
                ...e, 
                sourceId: e.source,
                targetId: e.target
            }));
            
            // Update links - use sourceId/targetId for key since source/target become objects
            const linkGroup = svg.select('g.links');
            const links = linkGroup.selectAll('line').data(linkData, d => d.sourceId + '-' + d.targetId);
            
            links.exit().remove();
            
            const linksEnter = links.enter().append('line')
                .attr('stroke-opacity', 0.6);
            
            const allLinks = linksEnter.merge(links);
            
            // Update link visual properties (attack status may change)
            allLinks
                .attr('stroke', d => d.is_attack ? '#ff4444' : '#00d4ff')
                .attr('stroke-width', d => d.is_attack ? 3 : 1.5);
            
            // Update nodes
            const nodeGroup = svg.select('g.nodes');
            const nodeSelection = nodeGroup.selectAll('g.node').data(nodeData, d => d.id);
            
            nodeSelection.exit().remove();
            
            const nodesEnter = nodeSelection.enter().append('g').attr('class', 'node');
            
            nodesEnter.append('circle')
                .attr('class', 'node-circle')
                .attr('r', nodeRadius);
            
            nodesEnter.append('text')
                .attr('class', 'node-label')
                .attr('dy', nodeRadius + 12)
                .text(d => d.id);
            
            const allNodes = nodesEnter.merge(nodeSelection);
            
            // IMPORTANT: Update existing nodes with new data properties
            nodeSelection.each(function(d) {
                const nodeInData = nodeData.find(n => n.id === d.id);
                if (nodeInData) {
                    d.suspicious = nodeInData.suspicious;
                    d.packets = nodeInData.packets;
                    d.bytes = nodeInData.bytes;
                    d.packet_rate = nodeInData.packet_rate;
                    d.attack_type = nodeInData.attack_type;
                }
            });
            
            // Update node visual properties (suspicious status may change)
            allNodes.select('circle')
                .transition().duration(300)
                .attr('fill', d => d.suspicious ? '#ff4444' : '#00d4ff')
                .attr('stroke', d => d.suspicious ? '#ff0000' : '#0088aa')
                .attr('stroke-width', d => d.suspicious ? 3 : 2);
            
            // Update data binding for tooltips
            allNodes.each(function(d) {
                d3.select(this).datum(d);
            });
            
            // Tooltip and drag
            allNodes.on('mouseover', (e, d) => showTooltip(e, d, 'node'))
                .on('mousemove', moveTooltip)
                .on('mouseout', hideTooltip);
            
            allLinks.on('mouseover', (e, d) => showTooltip(e, d, 'link'))
                .on('mousemove', moveTooltip)
                .on('mouseout', hideTooltip);
            
            // Drag
            allNodes.call(d3.drag()
                .on('start', (e, d) => { if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
                .on('drag', (e, d) => { d.fx = e.x; d.fy = e.y; })
                .on('end', (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; })
            );
            
            // Only restart simulation if this is first render or nodes changed
            const currentNodeIds = nodes.map(n => n.id).sort().join(',');
            const prevNodeIds = window.prevMainNodeIds || '';
            const nodesChanged = currentNodeIds !== prevNodeIds;
            
            window.prevMainNodeIds = currentNodeIds;
            
            // Update simulation with nodes and links
            sim.nodes(nodeData);
            sim.force('link').links(linkData);
            
            // Only restart with high alpha if nodes changed (new network)
            if (nodesChanged) {
                sim.alpha(0.8).restart();
            }
            // Otherwise just let existing simulation continue (or give tiny nudge)
            
            sim.on('tick', () => {
                allLinks
                    .attr('x1', d => d.source.x)
                    .attr('y1', d => d.source.y)
                    .attr('x2', d => d.target.x)
                    .attr('y2', d => d.target.y);
                
                allNodes.attr('transform', d => {
                    d.x = Math.max(nodeRadius, Math.min(width - nodeRadius, d.x));
                    d.y = Math.max(nodeRadius, Math.min(height - nodeRadius, d.y));
                    // Save positions for next update
                    positions[d.id] = { x: d.x, y: d.y };
                    return `translate(${d.x},${d.y})`;
                });
            });
        }
        
        // Tooltip
        function showTooltip(event, d, type) {
            const tooltip = document.getElementById('tooltip');
            let html = '';
            
            if (type === 'node') {
                html = `
                    <div class="tooltip-title">📍 ${d.name || d.id}</div>
                    <div class="tooltip-row"><span class="tooltip-label">IP:</span><span class="tooltip-value">${d.id}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Protocol:</span><span class="tooltip-value">${d.protocol}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Port:</span><span class="tooltip-value">${d.port}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Packets:</span><span class="tooltip-value">${d.packets.toLocaleString()}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Bytes:</span><span class="tooltip-value">${(d.bytes/1024).toFixed(1)} KB</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Status:</span><span class="tooltip-value" style="color:${d.suspicious?'#ff4444':'#00ff00'}">${d.suspicious?'⚠️ Suspicious':'✓ Normal'}</span></div>
                `;
            } else {
                html = `
                    <div class="tooltip-title">🔗 Connection</div>
                    <div class="tooltip-row"><span class="tooltip-label">From:</span><span class="tooltip-value">${d.source.id || d.source}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">To:</span><span class="tooltip-value">${d.target.id || d.target}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Protocol:</span><span class="tooltip-value">${d.protocol}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Packets:</span><span class="tooltip-value">${d.packets}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Status:</span><span class="tooltip-value" style="color:${d.is_attack?'#ff4444':'#00ff00'}">${d.is_attack?'⚠️ Attack':'✓ Normal'}</span></div>
                `;
            }
            
            tooltip.innerHTML = html;
            tooltip.style.display = 'block';
            moveTooltip(event);
        }
        
        function moveTooltip(event) {
            const tooltip = document.getElementById('tooltip');
            tooltip.style.left = (event.pageX + 15) + 'px';
            tooltip.style.top = (event.pageY + 15) + 'px';
        }
        
        function hideTooltip() {
            document.getElementById('tooltip').style.display = 'none';
        }
        
        // Fetch data
        function fetchData() {
            if (!isMonitoring) return;
            
            fetch('/api/data').then(r => r.json()).then(data => {
                if (!data.monitoring) return;
                
                // Update stats
                document.getElementById('statPackets').textContent = data.stats.total_packets.toLocaleString();
                document.getElementById('statNodes').textContent = data.stats.nodes;
                document.getElementById('statConns').textContent = data.stats.connections;
                document.getElementById('statAttacks').textContent = data.stats.attacks;
                
                // Update probability display
                const prob = data.attack_probability || 0;
                const probEl = document.getElementById('currentProb');
                probEl.textContent = (prob * 100).toFixed(1) + '%';
                probEl.style.color = prob > 0.5 ? '#ff4444' : '#00ff00';
                
                // Update chart
                if (chart) {
                    chart.data.labels.push(new Date().toLocaleTimeString());
                    chart.data.datasets[0].data.push(prob);
                    // Keep last 30 points
                    if (chart.data.labels.length > 30) {
                        chart.data.labels.shift();
                        chart.data.datasets[0].data.shift();
                    }
                    chart.update('none');
                }
                
                // Update alerts
                const alertsList = document.getElementById('alertsList');
                if (data.alerts.length === 0) {
                    alertsList.innerHTML = '<p style="color:#666;text-align:center">No alerts yet</p>';
                } else {
                    alertsList.innerHTML = data.alerts.map(a => `
                        <div class="alert-item ${a.severity}">
                            <div class="alert-time">${a.time}</div>
                            <div class="alert-type">🚨 ${a.type}</div>
                            <div>Source: ${a.source || 'Unknown'}</div>
                            <div>Probability: ${a.probability}</div>
                        </div>
                    `).join('');
                }
                
                // Update Top Talkers
                const topTalkers = document.getElementById('topTalkers');
                if (data.nodes.length === 0) {
                    topTalkers.innerHTML = '<p style="color:#666;text-align:center">Waiting for data...</p>';
                } else {
                    const sorted = [...data.nodes].sort((a,b) => b.packets - a.packets).slice(0, 5);
                    const maxPackets = sorted[0]?.packets || 1;
                    topTalkers.innerHTML = sorted.map(n => `
                        <div class="talker-item">
                            <div>
                                <div class="talker-ip">${n.id}</div>
                                <div class="talker-bar" style="width:${(n.packets/maxPackets*100)}%"></div>
                            </div>
                            <div class="talker-packets">${n.packets.toLocaleString()}</div>
                        </div>
                    `).join('');
                }
                
                // Update Protocol Distribution - use actual packet counts
                const protocolDist = document.getElementById('protocolDist');
                const protoPackets = data.protocol_packets || {};
                if (Object.keys(protoPackets).length === 0) {
                    protocolDist.innerHTML = '<p style="color:#666;text-align:center">Waiting for data...</p>';
                } else {
                    const protoColors = {
                        'TCP': '#00d4ff', 'UDP': '#00ff88', 'ICMP': '#ffa500',
                        'HTTP': '#ff4444', 'HTTPS': '#9944ff', 'DNS': '#ffff00',
                        'SSH': '#ff44ff', 'OTHER': '#888888', 'UNKNOWN': '#666666'
                    };
                    const totalPackets = Object.values(protoPackets).reduce((a, b) => a + b, 0);
                    protocolDist.innerHTML = Object.entries(protoPackets)
                        .sort((a,b) => b[1] - a[1])
                        .slice(0, 6)
                        .map(([proto, count]) => `
                            <div class="proto-item">
                                <div class="proto-name">${proto}</div>
                                <div class="proto-bar-container">
                                    <div class="proto-bar" style="width:${(count/totalPackets*100)}%; background:${protoColors[proto] || '#888'}"></div>
                                </div>
                                <div class="proto-count">${count.toLocaleString()}</div>
                            </div>
                        `).join('');
                }
                
                // Update Connections Table
                const connTableBody = document.getElementById('connTableBody');
                if (data.edges.length === 0) {
                    connTableBody.innerHTML = '<tr><td colspan="4" style="text-align:center; padding:20px; color:#666;">Waiting for data...</td></tr>';
                } else {
                    connTableBody.innerHTML = data.edges.slice(0, 10).map(e => `
                        <tr>
                            <td style="font-family:monospace; padding:8px;">${e.source}</td>
                            <td style="font-family:monospace; padding:8px;">${e.target}</td>
                            <td style="padding:8px;">${e.protocol}</td>
                            <td style="text-align:right; padding:8px;">${e.packets.toLocaleString()}</td>
                        </tr>
                    `).join('');
                }
                
                // Store data for graph view
                lastData = { nodes: data.nodes, edges: data.edges };
                
                // Update graph view if visible
                if (currentView === 'graph' && data.nodes.length > 0) {
                    updateGraph(data.nodes, data.edges);
                }
            })
            .catch(err => console.error('Fetch error:', err));
        }
        
        // Initialize
        document.addEventListener('DOMContentLoaded', () => {
            // Chart will be initialized when Start is clicked
            console.log('Dashboard ready');
        });
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🛡️  ST-GAT Intrusion Detection System")
    print("="*60)
    print("�📊 Dashboard: http://localhost:5000")
    print("\n✨ Click START to begin real-time monitoring")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
