"""Verify the cached files match a fresh conversion from office_cpu_benchmark.py."""
from pathlib import Path
import json
import office_mixed_cache as cache
cached,_,hit=cache.prepare(lamp_facing='toward',chair=True)
fresh=Path(__file__).resolve().parent/'output-cpu79-uncached-0/meshes'
manifest=json.loads((cached/'manifest.json').read_text(encoding='utf8'))
for name,expected in manifest['files'].items():
 assert cache.digest(fresh/name)==expected, name
print('cache_hit',hit,'byte_identical_files',len(manifest['files']))
