import os
import subprocess
import time
from flask import Flask, render_template, request, redirect, url_for, send_file, flash

# ==========================================
# FILE: app.py
# PURPOSE: Flask web server to handle user interface and trigger MPI tasks.
# WHAT WE USE: Flask, subprocess
# WHY WE USE IT:
#   1. Flask: A lightweight web framework to serve HTML pages and handle HTTP requests.
#   2. request: To retrieve uploaded files from the user.
#   3. subprocess.run: To execute the MS-MPI terminal command ('mpiexec') from within Python.
# ==========================================

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flash_messages'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    """
    Renders the main upload page.
    """
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Receives the uploaded video file, saves it, and triggers MPI processing.
    """
    if 'video' not in request.files:
        flash('No file part')
        return redirect(request.url)
        
    file = request.files['video']
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
        
    if file:
        filename = file.filename
        input_path = os.path.join(UPLOAD_FOLDER, filename)
        output_filename = f"processed_{filename}"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        
        # Save the uploaded file
        file.save(input_path)
        
        # Determine number of processes to use (e.g., 4)
        num_processes = 4
        
        start_time = time.time()
        
        # Define the MPI command to run main_mpi.py
        # We use the absolute path to mpiexec so it works even if PATH is not updated.
        command = [
            r'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe', '-n', str(num_processes),
            'python', 'main_mpi.py',
            input_path, output_path
        ]
        
        try:
            # Execute the command
            print(f"Executing: {' '.join(command)}")
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            
            # Optionally print the output logs to the console
            print("MPI Output:\n", result.stdout)
            
        except subprocess.CalledProcessError as e:
            flash(f"Error during MPI processing: {e.stderr}")
            return redirect(url_for('index'))
            
        end_time = time.time()
        processing_time = end_time - start_time
        
        seq_time = 0.0
        for line in result.stdout.split('\n'):
            if "Total Sequential Time:" in line:
                try:
                    seq_time = float(line.split(':')[-1].strip())
                except:
                    pass
        
        return render_template('index.html', 
                               success=True, 
                               output_filename=output_filename,
                               processing_time=round(processing_time, 2),
                               sequential_time=round(seq_time, 2),
                               logs=result.stdout.split('\n'))

@app.route('/download/<filename>')
def download_file(filename):
    """
    Provides the processed video file for download.
    """
    output_path = os.path.join(OUTPUT_FOLDER, filename)
    if os.path.exists(output_path):
        return send_file(output_path, as_attachment=True)
    else:
        flash("File not found.")
        return redirect(url_for('index'))

if __name__ == '__main__':
    # Run the Flask app on localhost (127.0.0.1) on port 5000
    app.run(debug=True, port=5000)
