"""Full reproducible build with independent data and output checks."""
import os,sys,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for script in ['data/rebuild_jma_errors.py','data/check_jma_transcription.py','fit_baselines.py','verify.py','initial_position.py','figures.py','test_forecast.py']:
        subprocess.run([sys.executable,'-X','utf8',str(HERE/script)],cwd=HERE,env=env,check=True)
