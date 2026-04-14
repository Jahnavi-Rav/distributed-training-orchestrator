# Distributed Training Orchestrator

A custom orchestration engine for **distributed LLM training** across heterogeneous GPU clusters.

## Features
- Dynamic load balancing across GPU nodes
- Fault-tolerant checkpointing and resume
- gRPC-based inter-node communication
- NCCL-optimized all-reduce operations
- Kubernetes-native deployment

## Architecture
```
Orchestrator
├── scheduler/         # Job scheduling & resource allocation
│   ├── resource_manager.py
│   └── job_queue.py
├── communication/     # gRPC inter-node comms
│   ├── grpc_server.py
│   └── proto/
├── checkpointing/     # Fault-tolerant state mgmt
│   └── checkpoint_manager.py
├── monitoring/        # Metrics & health checks
│   └── metrics_collector.py
└── main.py
```

## Tech Stack
- **Framework:** PyTorch + FSDP
- **Communication:** NCCL, gRPC
- **Orchestration:** Kubernetes, Helm
- **Monitoring:** Prometheus, Grafana

## Quickstart
```bash
pip install -r requirements.txt
python main.py --config config.yaml --nodes 8 --gpus-per-node 4
```

## Results
- 94% GPU utilization across 32 A100 nodes
- Sub-second failover with automatic checkpoint resumption
- Linear scaling up to 256 GPUs
