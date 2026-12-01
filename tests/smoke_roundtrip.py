"""Manual integration smoke: real training, exclusive adapter save, reload and two DSpark requests."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent.parent

def cli(module,*args):
    proc=subprocess.run([sys.executable,'-m',module,*map(str,args)],cwd=ROOT,check=True,capture_output=True,text=True,
                        timeout=240,env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
    return proc.stdout

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)/'demo.npz'; report=Path(td)/'fit.json'
        print(cli('metallic.fit_head','--preamble','tests/harbor-notes.txt','--data','tests/harbor-qa.json','--steps',6,'--save',dest,'--json',report))
        info=json.loads(report.read_text()); assert dest.is_file() and info['steps']==6 and not info['built_fp32_weight']
        out=cli('metallic.generate','--adapter',dest,'--kernel','--cap',4,'--tokens',8,
                '--preamble','tests/harbor-handbook.txt','--cache-native-chunks','--prefix-cache-mib',256,
                '--prompt','How much rain was measured?','--prompt','Where is the cabinet?')
        assert 'prefix 0 reused' in out and 'prefix 512 reused' in out, out
        print(out); print('real adapter save/load, target readout and native-prefix reuse OK')
