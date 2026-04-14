"""
Distributed Training Orchestrator
Custom orchestration engine for distributed LLM training across heterogeneous GPU clusters
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from enum import Enum
import socket


class GPUType(Enum):
    """Supported GPU types"""
    A100_80GB = "A100-80GB"
    A100_40GB = "A100-40GB"
    H100 = "H100"
    V100 = "V100"
    A6000 = "A6000"


class NodeStatus(Enum):
    """Status of compute nodes"""
    IDLE = "idle"
    RUNNING = "running"
    FAILED = "failed"
    MAINTENANCE = "maintenance"


@dataclass
class GPUNode:
    """Represents a single GPU node in the cluster"""
    node_id: str
    hostname: str
    gpu_type: GPUType
    gpu_count: int
    memory_total_gb: float
    memory_available_gb: float
    compute_capability: str
    bandwidth_gbps: float
    status: NodeStatus = NodeStatus.IDLE
    current_job_id: Optional[str] = None
    utilization: float = 0.0
    
    def can_accept_job(self, required_memory_gb: float) -> bool:
        """Check if node can accept a new job"""
        return (self.status == NodeStatus.IDLE and 
                self.memory_available_gb >= required_memory_gb)


@dataclass
class TrainingJob:
    """Represents a distributed training job"""
    job_id: str
    model_name: str
    model_size_params: int
    batch_size: int
    sequence_length: int
    required_gpus: int
    required_memory_per_gpu_gb: float
    parallelism_strategy: str  # 'data', 'tensor', 'pipeline', 'hybrid'
    assigned_nodes: List[str] = field(default_factory=list)
    status: str = "pending"
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    
    def get_memory_requirement(self) -> float:
        """Calculate total memory requirement"""
        # Simplified: actual calculation would consider model architecture
        param_memory = (self.model_size_params * 4) / (1024**3)  # 4 bytes per param
        activation_memory = (self.batch_size * self.sequence_length * 2048 * 4) / (1024**3)
        gradient_memory = param_memory
        optimizer_memory = param_memory * 2  # Adam has 2 states
        
        total_per_gpu = (param_memory + activation_memory + gradient_memory + optimizer_memory) / self.required_gpus
        return total_per_gpu * 1.2  # 20% overhead


class LoadBalancer:
    """Dynamic load balancing across heterogeneous GPUs"""
    
    def __init__(self):
        self.gpu_performance_scores = {
            GPUType.H100: 1.0,
            GPUType.A100_80GB: 0.85,
            GPUType.A100_40GB: 0.80,
            GPUType.A6000: 0.50,
            GPUType.V100: 0.40
        }
        
    def calculate_node_score(self, node: GPUNode, job: TrainingJob) -> float:
        """Calculate suitability score for a node"""
        # Performance score
        perf_score = self.gpu_performance_scores.get(node.gpu_type, 0.5)
        
        # Memory efficiency (prefer nodes with just enough memory)
        required_mem = job.get_memory_requirement()
        mem_ratio = required_mem / node.memory_total_gb
        mem_score = 1.0 - abs(mem_ratio - 0.7)  # Prefer ~70% utilization
        
        # Bandwidth score
        bandwidth_score = min(node.bandwidth_gbps / 400.0, 1.0)  # 400 GBps is ideal
        
        # Combine scores
        total_score = (perf_score * 0.5 + mem_score * 0.3 + bandwidth_score * 0.2)
        
        # Penalty for already loaded nodes
        if node.utilization > 0.8:
            total_score *= 0.5
            
        return total_score
        
    def select_nodes(self, available_nodes: List[GPUNode], job: TrainingJob) -> List[GPUNode]:
        """Select best nodes for a job using dynamic load balancing"""
        # Calculate scores for all available nodes
        node_scores = [(node, self.calculate_node_score(node, job)) 
                       for node in available_nodes
                       if node.can_accept_job(job.get_memory_requirement())]
        
        # Sort by score
        node_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Select top nodes
        gpus_needed = job.required_gpus
        selected_nodes = []
        total_gpus = 0
        
        for node, score in node_scores:
            if total_gpus >= gpus_needed:
                break
            selected_nodes.append(node)
            total_gpus += node.gpu_count
            
        return selected_nodes if total_gpus >= gpus_needed else []


class DistributedTrainingOrchestrator:
    """Main orchestrator for distributed training"""
    
    def __init__(self):
        self.nodes: Dict[str, GPUNode] = {}
        self.jobs: Dict[str, TrainingJob] = {}
        self.load_balancer = LoadBalancer()
        self.job_queue: List[TrainingJob] = []
        
    def register_node(self, node: GPUNode):
        """Register a new GPU node"""
        self.nodes[node.node_id] = node
        print(f"Registered node {node.node_id}: {node.gpu_count}x {node.gpu_type.value}")
        
    def submit_job(self, job: TrainingJob) -> bool:
        """Submit a new training job"""
        self.jobs[job.job_id] = job
        self.job_queue.append(job)
        print(f"Job {job.job_id} submitted: {job.model_name} ({job.model_size_params/1e9:.1f}B params)")
        return True
        
    def schedule_jobs(self):
        """Schedule pending jobs to available nodes"""
        available_nodes = [n for n in self.nodes.values() if n.status == NodeStatus.IDLE]
        
        for job in self.job_queue[:]:
            if job.status != "pending":
                continue
                
            # Try to find suitable nodes
            selected_nodes = self.load_balancer.select_nodes(available_nodes, job)
            
            if selected_nodes:
                # Assign job to nodes
                job.assigned_nodes = [n.node_id for n in selected_nodes]
                job.status = "scheduled"
                job.start_time = time.time()
                
                # Update node status
                for node in selected_nodes:
                    node.status = NodeStatus.RUNNING
                    node.current_job_id = job.job_id
                    node.utilization = 0.85  # Simulated
                    available_nodes.remove(node)
                    
                print(f"Job {job.job_id} scheduled on nodes: {job.assigned_nodes}")
                self.job_queue.remove(job)
            else:
                print(f"Job {job.job_id} waiting for resources...")
                
    def get_cluster_stats(self) -> Dict:
        """Get cluster utilization statistics"""
        total_gpus = sum(n.gpu_count for n in self.nodes.values())
        idle_gpus = sum(n.gpu_count for n in self.nodes.values() if n.status == NodeStatus.IDLE)
        running_gpus = total_gpus - idle_gpus
        
        gpu_types = {}
        for node in self.nodes.values():
            gpu_type = node.gpu_type.value
            if gpu_type not in gpu_types:
                gpu_types[gpu_type] = 0
            gpu_types[gpu_type] += node.gpu_count
            
        return {
            'total_nodes': len(self.nodes),
            'total_gpus': total_gpus,
            'idle_gpus': idle_gpus,
            'running_gpus': running_gpus,
            'utilization': running_gpus / total_gpus if total_gpus > 0 else 0,
            'gpu_types': gpu_types,
            'pending_jobs': len(self.job_queue),
            'running_jobs': len([j for j in self.jobs.values() if j.status == 'scheduled'])
        }
        
    def simulate_job_completion(self, job_id: str):
        """Simulate job completion and free resources"""
        if job_id not in self.jobs:
            return
            
        job = self.jobs[job_id]
        job.status = "completed"
        job.end_time = time.time()
        
        # Free nodes
        for node_id in job.assigned_nodes:
            if node_id in self.nodes:
                node = self.nodes[node_id]
                node.status = NodeStatus.IDLE
                node.current_job_id = None
                node.utilization = 0.0
                
        duration = job.end_time - job.start_time if job.start_time else 0
        print(f"Job {job_id} completed in {duration:.2f}s")
        
    async def run_orchestration_loop(self, duration_seconds: int = 30):
        """Main orchestration loop"""
        print("Starting distributed training orchestrator...")
        start_time = time.time()
        iteration = 0
        
        while time.time() - start_time < duration_seconds:
            # Schedule pending jobs
            self.schedule_jobs()
            
            # Simulate some job completions
            if iteration % 5 == 0:
                running_jobs = [j for j in self.jobs.values() if j.status == 'scheduled']
                if running_jobs:
                    completed_job = running_jobs[0]
                    self.simulate_job_completion(completed_job.job_id)
            
            # Print stats
            if iteration % 3 == 0:
                stats = self.get_cluster_stats()
                print(f"\n--- Cluster Stats (iteration {iteration}) ---")
                print(f"Nodes: {stats['total_nodes']}, GPUs: {stats['total_gpus']}")
                print(f"Utilization: {stats['utilization']*100:.1f}%")
                print(f"Running jobs: {stats['running_jobs']}, Pending: {stats['pending_jobs']}")
                
            iteration += 1
            await asyncio.sleep(1)
            
        print("\nOrchestration complete!")


async def main():
    """Example usage"""
    orchestrator = DistributedTrainingOrchestrator()
    
    # Register heterogeneous GPU cluster
    orchestrator.register_node(GPUNode(
        node_id="node-001",
        hostname="gpu-server-01.cluster",
        gpu_type=GPUType.H100,
        gpu_count=8,
        memory_total_gb=640,
        memory_available_gb=640,
        compute_capability="9.0",
        bandwidth_gbps=400
    ))
    
    orchestrator.register_node(GPUNode(
        node_id="node-002",
        hostname="gpu-server-02.cluster",
        gpu_type=GPUType.A100_80GB,
        gpu_count=8,
        memory_total_gb=640,
        memory_available_gb=640,
        compute_capability="8.0",
        bandwidth_gbps=300
    ))
    
    orchestrator.register_node(GPUNode(
        node_id="node-003",
        hostname="gpu-server-03.cluster",
        gpu_type=GPUType.A100_40GB,
        gpu_count=4,
        memory_total_gb=160,
        memory_available_gb=160,
        compute_capability="8.0",
        bandwidth_gbps=200
    ))
    
    # Submit training jobs
    orchestrator.submit_job(TrainingJob(
        job_id="job-001",
        model_name="GPT-70B",
        model_size_params=70_000_000_000,
        batch_size=32,
        sequence_length=4096,
        required_gpus=8,
        required_memory_per_gpu_gb=60,
        parallelism_strategy="tensor+pipeline"
    ))
    
    orchestrator.submit_job(TrainingJob(
        job_id="job-002",
        model_name="LLaMA-13B",
        model_size_params=13_000_000_000,
        batch_size=64,
        sequence_length=2048,
        required_gpus=4,
        required_memory_per_gpu_gb=30,
        parallelism_strategy="data"
    ))
    
    orchestrator.submit_job(TrainingJob(
        job_id="job-003",
        model_name="BERT-Large",
        model_size_params=340_000_000,
        batch_size=128,
        sequence_length=512,
        required_gpus=2,
        required_memory_per_gpu_gb=15,
        parallelism_strategy="data"
    ))
    
    # Run orchestration
    await orchestrator.run_orchestration_loop(duration_seconds=20)


if __name__ == "__main__":
    asyncio.run(main())
