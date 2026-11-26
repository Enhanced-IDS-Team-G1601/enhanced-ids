import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.environ.get('IDS_VENV_DIR', os.path.join(PROJECT_ROOT, '.venv-stable'))

def get_python_executable():
    """
    Returns the path to the python executable within the virtual environment.
    """
    if sys.platform == 'win32':
        return os.path.join(VENV_DIR, 'Scripts', 'python.exe')
    return os.path.join(VENV_DIR, 'bin', 'python')

def get_pip_executable():
    """
    Returns the path to the pip executable within the virtual environment.
    """
    if sys.platform == 'win32':
        return os.path.join(VENV_DIR, 'Scripts', 'pip.exe')
    return os.path.join(VENV_DIR, 'bin', 'pip')

def _python_is_usable(executable):
    """Reject Python shims whose standard library cannot initialize."""
    try:
        result = subprocess.run(
            [executable, '-c', 'import encodings, ssl, venv; print("ok")'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, text=True
        )
        return result.returncode == 0 and 'ok' in result.stdout
    except (OSError, subprocess.SubprocessError):
        return False

def find_base_python():
    """Find a usable interpreter instead of blindly inheriting a broken IDE Python."""
    candidates = []
    configured = os.environ.get('IDS_PYTHON')
    if configured:
        candidates.append(configured)
    candidates.append(sys.executable)
    local_app_data = os.environ.get('LOCALAPPDATA')
    if local_app_data:
        # The project pins scikit-learn 1.5.0 / NumPy 1.26.4. Use the tested
        # CPython 3.12 ABI instead of preferring newer interpreter builds.
        for version in ('Python312',):
            candidates.append(os.path.join(local_app_data, 'Programs', 'Python', version, 'python.exe'))
    candidates.extend(('py -3.12', 'python3.12', 'python3'))
    for candidate in candidates:
        if not candidate:
            continue
        if candidate.startswith('py ') or candidate in {'python3.12', 'python3'}:
            try:
                result = subprocess.run(candidate.split() + ['-c', 'import sys; print(sys.executable); print(sys.version_info[:2])'],
                                        capture_output=True, text=True, timeout=10)
                if result.returncode == 0 and '(3, 12)' in result.stdout and _python_is_usable(result.stdout.splitlines()[0]):
                    return result.stdout.splitlines()[0]
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
        elif os.path.isfile(candidate) and _python_is_usable(candidate):
            try:
                version = subprocess.run([candidate, '-c', 'import sys; print(sys.version_info[:2])'],
                                         capture_output=True, text=True, timeout=10)
                if version.returncode == 0 and '(3, 12)' in version.stdout:
                    return candidate
            except (OSError, subprocess.SubprocessError):
                pass
    raise RuntimeError(
        'No usable CPython 3.12 installation was found. Install CPython 3.12 '
        'for the pinned package set, or set IDS_PYTHON to its full executable path. '
    )

def is_venv_valid():
    """
    Checks if the virtual environment exists and is functional at the current project location.
    Virtual environments contain hardcoded absolute paths, so moving or renaming the project directory breaks them.
    """
    python_exe = get_python_executable()
    if not os.path.exists(python_exe):
        return False

    cfg_file = os.path.join(VENV_DIR, 'pyvenv.cfg')
    try:
        with open(cfg_file, encoding='utf-8') as cfg:
            configured_home = next(
                line.split('=', 1)[1].strip()
                for line in cfg if line.lower().startswith('home =')
            )
        expected_home = os.path.dirname(find_base_python())
        if os.path.normcase(os.path.abspath(configured_home)) != os.path.normcase(os.path.abspath(expected_home)):
            return False
    except (OSError, StopIteration, RuntimeError):
        return False
    
    try:
        res = subprocess.run(
            [python_exe, '-c', 'import encodings, ssl, venv, pip, sys; print(sys.version_info[:2])'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5, text=True
        )
        return res.returncode == 0 and '(3, 12)' in res.stdout
    except Exception:
        return False

def setup_venv():
    """
    Creates a virtual environment and installs dependencies if not already present or if invalid/moved.
    """
    if os.path.exists(VENV_DIR) and not is_venv_valid():
        raise RuntimeError(
            f"The existing environment at {VENV_DIR} is invalid or incompatible. "
            "It was left untouched. Set IDS_VENV_DIR to a new empty path and rerun, "
            "or remove the old environment yourself after reviewing it."
        )

    if not os.path.exists(VENV_DIR):
        base_python = find_base_python()
        print(f"Creating fresh virtual environment in {VENV_DIR}...")
        subprocess.run([base_python, '-m', 'venv', VENV_DIR], check=True)
        print("Virtual environment created successfully.")
    else:
        print("Valid virtual environment found.")

    python_exe = get_python_executable()
    pip_exe = get_pip_executable()
    
    # Keep the ensurepip version. Prerelease Python builds can be incompatible
    # with the newest pip release and fail during pip startup.

    # Install requirements
    req_file = os.path.join(PROJECT_ROOT, 'requirements.txt')
    if os.path.exists(req_file):
        print(f"Installing dependencies from {req_file}...")
        pip_temp = os.path.join(PROJECT_ROOT, '.pip-tmp')
        os.makedirs(pip_temp, exist_ok=True)
        pip_env = os.environ.copy()
        pip_env['TEMP'] = pip_temp
        pip_env['TMP'] = pip_temp
        subprocess.run([pip_exe, 'install', '-r', req_file], check=True, env=pip_env)
        print("Dependencies installed successfully.")
    else:
        print("Warning: requirements.txt not found. Skipping packages install.")

def train_model():
    """
    Executes model training using the virtual environment's python.
    """
    python_exe = get_python_executable()
    print("Pre-training Random Forest classifier and building XAI baseline context...")
    
    # We execute an inline script in the virtual environment python context
    script = (
        "import sys, os; "
        "sys.path.insert(0, os.path.abspath('.')); "
        "from backend.model_handler import train_ids_model; "
        "train_ids_model(num_samples=10000)"
    )
    
    subprocess.run([python_exe, '-c', script], check=True)
    print("Initial model training completed.")

def run_server():
    """
    Starts the FastAPI server with live reload.
    """
    python_exe = get_python_executable()
    print("\n" + "="*60)
    print("Starting Explainable AI IDS Server...")
    print("Dashboard will be available at: http://127.0.0.1:8000")
    print("="*60 + "\n")
    
    # We call uvicorn module inside the venv python
    cmd = [
        python_exe, '-m', 'uvicorn', 
        'backend.main:app', 
        '--host', '127.0.0.1', 
        '--port', '8000',
        '--reload',
        '--reload-dir', os.path.join(PROJECT_ROOT, 'backend'),
        '--reload-dir', os.path.join(PROJECT_ROOT, 'frontend')
    ]
    
    # Run uvicorn server (blocks process until terminated)
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nStopping IDS Server. Goodbye!")

if __name__ == '__main__':
    # Ensure current working directory is project root
    os.chdir(PROJECT_ROOT)
    
    try:
        setup_venv()
        
        # Startup must not train or overwrite the user's saved model artifacts.
        model_path = os.path.join(PROJECT_ROOT, 'data', 'model.joblib')
        detector_path = os.path.join(PROJECT_ROOT, 'data', 'isolation_forest.joblib')
        metrics_path = os.path.join(PROJECT_ROOT, 'data', 'metrics.joblib')
        if not (os.path.exists(model_path) and os.path.exists(detector_path) and os.path.exists(metrics_path)):
            print("Model artifacts are missing or incomplete. Automatic training is disabled; "
                  "use the administrator's explicit training action only if you choose to train.")
        else:
            print("Trained model found. Skipping initial training step.")
            
        run_server()
        
    except Exception:
        print("\nStartup failed. Check the Python 3.12 installation, environment, and dependency configuration.", file=sys.stderr)
        sys.exit(1)

