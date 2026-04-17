# Metaflow example flows

Two flows for getting started with Metaflow on an Outerbounds workstation.

---

## `metaflow_demo.py`

A tour of the core Metaflow primitives: parameters, linear steps, branching, joining, and artifact persistence.

### Flow structure

```
start
  ├── process_text
  └── process_numbers
        └── join
              └── end
```

`start` fans out to two parallel branches. `process_text` produces a string artifact from the `--greeting` parameter. `process_numbers` applies the `--multiplier` parameter to a list of integers. `join` collects both branches and merges their artifacts, then `end` prints a run summary.

### Usage

```bash
python $HOME/flows/metaflow_demo.py run

# Override parameters
python $HOME/flows/metaflow_demo.py run --greeting "Howdy" --multiplier 5

# Print the DAG without running
python $HOME/flows/metaflow_demo.py run show
```

### Inspecting artifacts after a run

```python
from metaflow import Flow

run = Flow("BasicFlow").latest_run
print(run["end"].task.data.message)
print(run["end"].task.data.numbers)
```

### Key things to know

Metaflow only propagates artifacts downstream that you explicitly assign. After a branch/join, any artifact set in `start` must be re-assigned inside `join` to be visible in `end`. Use `self.merge_artifacts(inputs, include=[...])` as a cleaner alternative when forwarding several pass-through values.

The `Inputs` object passed to a join step is iterable but not a sequence. Wrap it in `list()` before calling `len()`.

---

## `gpu_flow.py`

Probes GPU availability and runs a CPU vs GPU matrix multiplication benchmark. Designed to run locally on an Outerbounds CUDA workstation without needing `@kubernetes` or `@resources`.

### Flow structure

```
start → probe → benchmark → end
```

`probe` collects GPU inventory via `nvidia-smi` and PyTorch's CUDA API and saves everything as Metaflow artifacts. `benchmark` multiplies two square matrices on CPU and GPU, times each with a proper `torch.cuda.synchronize()` call, and computes the speedup ratio. `end` prints a full summary and shows how to retrieve any result from the Metaflow client.

### Usage

```bash
python $HOME/flows/gpu_flow.py run

# Larger matrix = more pronounced GPU speedup (and higher VRAM usage)
python $HOME/flows/gpu_flow.py run --matrix_size 8192
```

### Inspecting artifacts after a run

```python
from metaflow import Flow

run = Flow("GPUProbeFlow").latest_run
data = run["end"].task.data

print(data.cuda_device_names)
print(f"Speedup: {data.speedup:.1f}x")
print(f"CPU: {data.cpu_time_s:.3f}s  GPU: {data.gpu_time_s:.3f}s")
```

### Key things to know

GPU timing requires `torch.cuda.synchronize()` before stopping the clock. CUDA operations are asynchronous, so without it the timer stops before the GPU has finished and the result is misleading.

Once you have confirmed what hardware is available, the natural next step is dispatching GPU work to a remote node by adding `@kubernetes(gpu=1)` to a step. The flow code stays identical; only the decorator changes.

---

## Requirements

```
metaflow
torch       # gpu_flow.py only
```

Both flows were developed and tested on an Outerbounds workstation using image
`006988687827.dkr.ecr.us-west-2.amazonaws.com/obp-workstations/nvidia/cuda:v0.31.0`
with Metaflow `2.19.21.1+obcheckpoint(0.2.10)`.