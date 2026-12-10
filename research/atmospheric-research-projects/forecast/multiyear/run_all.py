import os,sys,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for script in ['data/check_2021.py','annual.py','compare_years.py','figure.py','test_annual.py']:
        subprocess.run([sys.executable,'-X','utf8',str(HERE/script)],cwd=HERE,env=env,check=True)
