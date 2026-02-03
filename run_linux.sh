#!/bin/bash
# ST-GAT IDS Dashboard - Linux Run Script
# Run with sudo for packet capture

echo "========================================"
echo "ST-GAT Intrusion Detection System"
echo "========================================"
echo

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}[ERROR] Python3 is not installed${NC}"
    echo "Please install Python 3.8+:"
    echo "  Ubuntu/Debian: sudo apt install python3 python3-pip python3-venv"
    echo "  Arch Linux: sudo pacman -S python python-pip"
    exit 1
fi

# Get the script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo -e "${GREEN}[*] Activating virtual environment...${NC}"
    source venv/bin/activate
elif [ -d "stgat_env" ]; then
    echo -e "${GREEN}[*] Activating virtual environment...${NC}"
    source stgat_env/bin/activate
else
    echo -e "${YELLOW}[*] No virtual environment found. Using system Python.${NC}"
    echo -e "${YELLOW}    Consider creating one: python3 -m venv venv${NC}"
fi

# Check for required packages
echo -e "${GREEN}[*] Checking dependencies...${NC}"
if ! python3 -c "import flask" &> /dev/null; then
    echo -e "${YELLOW}[*] Installing dependencies...${NC}"
    pip install -r requirements.txt
fi

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    echo
    echo -e "${YELLOW}[!] Warning: Not running as root${NC}"
    echo -e "${YELLOW}    Packet capture requires elevated privileges${NC}"
    echo -e "${YELLOW}    Dashboard will use simulated data${NC}"
    echo
    echo -e "${GREEN}[*] For real packet capture, run:${NC}"
    echo -e "    sudo $0"
    echo
fi

# Run the dashboard
echo -e "${GREEN}[*] Starting ST-GAT IDS Dashboard...${NC}"
echo -e "${GREEN}[*] Open http://localhost:5000 in your browser${NC}"
echo

python3 run_dashboard.py
