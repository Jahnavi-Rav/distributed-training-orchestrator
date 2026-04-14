"""
Distributed Training Orchestrator
Main entry point for launching distributed LLM training jobs.
Author: Jahnavi Ravi
"""

import argparse
import logging
import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import FullyShardedDataParallel as FSDP
from scheduler.resource_manager import ResourceManager
from scheduler.job_queue import JobQueue
from communication.grpc_server import GRPCServer
from checkpointing.checkpoint_manager import CheckpointManager
from monitoring.metrics_collector import MetricsCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Distributed Training Orchestrator")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--gpus-per-node", type=int, default=8, help="GPUs per node")
    parser.add_argument("--rank", type=int, default=0, help="Global rank of this process")
    parser.add_argument("--world-size", type=int, default=None, help="Total number of processes")
    parser.add_argument("--master-addr", type=str, default="localhost", help="Master node address")
    parser.add_argument("--master-port", type=str, default="29500", help="Master node port")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_distributed(rank: int, world_size: int, master_addr: str, master_port: str):
    import os
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank % torch.cuda.device_count())
    logger.info(f"Process group initialized: rank={rank}, world_size={world_size}")


def cleanup_distributed():
    dist.destroy_process_group()


class DistributedOrchestrator:
    def __init__(self, config: dict, args):
        self.config = config
        self.args = args
        self.world_size = args.nodes * args.gpus_per_node
        self.resource_manager = ResourceManager(num_nodes=args.nodes, gpus_per_node=args.gpus_per_node)
        self.job_queue = JobQueue(max_concurrent=config.get("max_concurrent_jobs", 4))
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.get("checkpoint_dir", "./checkpoints"),
            keep_last_n=config.get("keep_last_n_checkpoints", 3),
        )
        self.metrics_collector = MetricsCollector(
            prometheus_port=config.get("prometheus_port", 9090)
        )

    def run(self):
        logger.info("Starting Distributed Training Orchestrator...")
        self.metrics_collector.start()

        # Resume from checkpoint if specified
        start_step = 0
        if self.args.resume:
            start_step = self.checkpoint_manager.load(self.args.resume)
            logger.info(f"Resumed from checkpoint at step {start_step}")

        # Allocate resources
        resources = self.resource_manager.allocate()
        logger.info(f"Allocated resources: {resources}")

        # Launch training job
        job = self.job_queue.submit(
            model_config=self.config["model"],
            data_config=self.config["data"],
            training_config=self.config["training"],
            resources=resources,
            start_step=start_step,
        )

        try:
            job.wait_for_completion()
            logger.info("Training job completed successfully.")
        except KeyboardInterrupt:
            logger.info("Training interrupted. Saving checkpoint...")
            self.checkpoint_manager.save(job.current_step, job.model_state)
        finally:
            self.resource_manager.release(resources)
            self.metrics_collector.stop()
            cleanup_distributed()


def main():
    args = parse_args()
    config = load_config(args.config)

    world_size = args.world_size or (args.nodes * args.gpus_per_node)
    setup_distributed(
        rank=args.rank,
        world_size=world_size,
        master_addr=args.master_addr,
        master_port=args.master_port,
    )

    orchestrator = DistributedOrchestrator(config=config, args=args)
    orchestrator.run()


if __name__ == "__main__":
    main()
