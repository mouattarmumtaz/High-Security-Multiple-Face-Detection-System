# Parallel and Distributed Computing (PDC) Topics Used in the Project

This project implements a variety of core PDC concepts to achieve significant performance speedups. Below is a breakdown of every PDC topic used, what it does, and exactly which file it can be found in.

---

### 1. Message Passing Interface (MPI)
**What it is:** A standardized means of exchanging messages between multiple computers or CPU cores running a parallel program across distributed memory.
**Where it is used:** `main_mpi.py`
**How it works:** We use the `mpi4py` library to wrap the MS-MPI runtime. 
- `MPI.COMM_WORLD`: This creates the global communicator that encompasses all processes.
- `comm.Get_rank()`: Identifies the unique ID (Rank) of the current process (Core).
- `comm.Get_size()`: Determines the total number of parallel processes available.

### 2. Master-Worker Architecture
**What it is:** A distributed system design where one central node (Master) coordinates the workload, and other nodes (Workers) perform the computation.
**Where it is used:** `main_mpi.py`
**How it works:** 
- In our code, `if rank == 0:` designates the Master.
- The Master handles video I/O, calculates how many frames exist, and divides the work.
- The Workers (`rank > 0`) simply wait to receive their frames, process them, and send them back. They do not worry about video reconstruction.

### 3. Data Decomposition (Data Parallelism)
**What it is:** Breaking a large dataset down into smaller chunks so that multiple processors can work on different pieces of the data simultaneously.
**Where it is used:** `main_mpi.py` (Lines 40-48)
**How it works:** The total number of video frames is divided by the number of MPI processes (`size`). The Master loops through the frames and creates a list of sub-lists (chunks), assigning an equal number of frames to each chunk so every CPU core has an equal workload.

### 4. Scatter and Gather (Collective Communication)
**What it is:** MPI operations that distribute data to all nodes and collect data back from all nodes simultaneously.
**Where it is used:** `main_mpi.py`
**How it works:** 
- **Scatter (`comm.scatter`)**: The Master takes the list of chunks and scatters them. Each worker automatically receives exactly one chunk of frames over the MPI network.
- **Gather (`comm.gather`)**: Once workers finish face detection, they return their processed frames. The Master gathers all these chunks back into a single array in the exact same order they were sent out, guaranteeing the video is rebuilt chronologically.

### 5. Multiprocessing / Subprocess Execution
**What it is:** Spawning new independent OS-level processes from a parent program.
**Where it is used:** `app.py`
**How it works:** The Flask web server runs on a single thread. When a user uploads a video, Flask uses `subprocess.run(['mpiexec', '-n', '4', ...])` to physically spawn 4 new isolated processes on the Windows operating system. This bridges the gap between a sequential web frontend and a parallel backend.

### 6. Benchmarking & Speedup Analysis
**What it is:** Measuring the execution time of parallel code versus sequential code to prove the efficiency (Amdahl's Law).
**Where it is used:** `main_mpi.py` and `app.py`
**How it works:** Each individual worker measures `time.time()` for its specific chunk. The Master then adds up the individual chunk times to estimate what the true **Sequential Time** would have been on 1 core. It compares this against the **Parallel Time** (wall-clock time), proving the distributed system is faster.
