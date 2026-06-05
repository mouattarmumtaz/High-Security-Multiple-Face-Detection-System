import sys
import time
from mpi4py import MPI
import video_utils
import face_detection

# ==========================================
# FILE: main_mpi.py
# PURPOSE: Distributed video processing using MS-MPI.
# ==========================================

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    if len(sys.argv) < 3:
        if rank == 0:
            print("Usage: mpiexec -n <cores> python main_mpi.py <input_video> <output_video>")
        sys.exit(1)
        
    input_video = sys.argv[1]
    output_video = sys.argv[2]
    
    frames = None
    fps = None
    width = None
    height = None
    chunks = None
    
    start_time = 0
    
    if rank == 0:
        print(f"[Master] Starting processing with {size} processes.")
        start_time = time.time()
        
        frames, fps, width, height = video_utils.extract_frames(input_video)
        total_frames = len(frames)
        print(f"[Master] Extracted {total_frames} frames.")
        
        chunk_size = total_frames // size
        chunks = []
        for i in range(size):
            start_idx = i * chunk_size
            if i == size - 1:
                end_idx = total_frames
            else:
                end_idx = start_idx + chunk_size
            chunks.append(frames[start_idx:end_idx])
            
    my_chunk = comm.scatter(chunks, root=0)
    
    processed_chunk = []
    frames_processed = 0
    
    # Measure processing time for this specific chunk
    chunk_start = time.time()
    for frame in my_chunk:
        processed_frame = face_detection.process_frame(frame)
        processed_chunk.append(processed_frame)
        frames_processed += 1
    chunk_time = time.time() - chunk_start
        
    print(f"[Worker {rank}] Processed {frames_processed} frames in {chunk_time:.2f}s.")
    
    all_processed_chunks = comm.gather(processed_chunk, root=0)
    all_chunk_times = comm.gather(chunk_time, root=0)
    
    if rank == 0:
        final_frames = []
        for chunk in all_processed_chunks:
            final_frames.extend(chunk)
            
        print(f"[Master] Reconstructing video to {output_video}...")
        video_utils.create_video(final_frames, fps, width, height, output_video)
        
        end_time = time.time()
        mpi_time = end_time - start_time
        
        # Total sequential time is exactly the sum of all individual chunk processing times
        total_sequential_time = sum(all_chunk_times)
        
        print(f"[Master] Total Sequential Time: {total_sequential_time:.2f}")
        print(f"[Master] Total MPI Time: {mpi_time:.2f}")
        
if __name__ == '__main__':
    main()
