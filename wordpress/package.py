"""Repackage the static shortcode plugin with a validated reduced projection."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import re
import tempfile
import zipfile
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--moments',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=json.loads(args.moments.read_text(encoding='utf-8'))
    dims={'w':(2,27),'bias':(27,),'projection':(32,14),'moments':(14,2,5,8)}
    if data.get('id')!='utvc-dpinn-0.1' or set(data)!=set(dims)|{'id'}:
        raise ValueError('wrong model')
    for name,shape in dims.items():
        a=np.asarray(data[name])
        if a.shape!=shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise ValueError(name)
    payload=json.dumps(data,allow_nan=False,separators=(',',':'))
    folder=Path(__file__).resolve().parent/'utvc-studio'
    src=(folder/'assets'/'studio.html').read_text(encoding='utf-8')
    src,n=re.subn(r'^const nnWeights=.*?;$',lambda m:'const nnWeights='+payload+';',src,flags=re.M)
    if n!=1 or src.count('<script>')!=1:
        raise ValueError('unexpected template')
    script=re.search(r'<script>(.*?)</script>',src,re.S)[1]
    digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    src,n=re.subn(r"script-src 'sha256-[^']+'","script-src 'sha256-"+digest+"'",src)
    if n!=1:
        raise ValueError('expected a single CSP script hash')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    # Keep the last good build intact until the new archive passes its CRC check.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        archive = Path(tmp) / 'studio.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for name in ['README_zhTW.md','assets/frame.js','assets/studio.html','utvc-studio.php']:
                content=src.encode() if name=='assets/studio.html' else (folder/name).read_bytes()
                z.writestr('utvc-studio/'+name,content)
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad is not None:
                raise zipfile.BadZipFile(f'Failed CRC check: {bad}')
        archive.replace(args.out)


if __name__=='__main__':
    main()
