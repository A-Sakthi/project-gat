"""
ST-GAT Intrusion Detection System

Spatio-Temporal Graph Attention Network for Dynamic Intrusion Detection
"""

from .config import *
from .preprocessing import DataPreprocessor
from .graph_construction import FlowBasedGraphBuilder, DynamicGraphBuilder
from .model import STGATClassifier, SpatioTemporalGAT
from .training import Trainer
from .testing import Tester

__version__ = "1.0.0"
__author__ = "AI Model Project"
