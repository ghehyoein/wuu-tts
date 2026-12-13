"""Inspect pronunciation choices using the planner distributed with either web release."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('version',choices=['1.0','2.0'])
    p.add_argument('mode',choices=['text','ipa'])
    p.add_argument('input')
    p.add_argument('--selections',default='{}',help='JSON mapping as accepted by the web worker')
    args=p.parse_args()
    archive=Path(__file__).resolve().parent/'wuu-tts'/'assets'/f'planner-{args.version}.zip'
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
        sys.path.insert(0,str(Path(tmp)/'speech'))
        import studio
        try:
            plan=studio.explicit(args.input) if args.mode=='ipa' else studio.text_plan(args.input,json.loads(args.selections))
            result={'plan':plan}
        except studio.ReadingRequired as e:
            result={'choice':e.args[0]}
        print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':
    main()
