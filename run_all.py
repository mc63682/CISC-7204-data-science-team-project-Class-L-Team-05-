from pathlib import Path
import subprocess,sys,os
ROOT=Path(__file__).resolve().parent
os.environ['MPLBACKEND']='Agg'
for folder,script in [('rq1','run_analysis.py'),('rq2','run_analysis.py'),('rq3','run_all.py')]:
    subprocess.run([sys.executable,script],cwd=ROOT/folder,check=True)
print('All three research questions completed.')
