"""Paired CPU benchmark for conservative filament bounding-sphere culling."""
import json
from pathlib import Path
import time
import numpy as np
from halogen115_trace import simulate

rows=[]
for seed in range(11601,11606):
    values=[]
    for cull in (False,True):
        stats=[0,0];start=time.perf_counter();result=simulate(100000,seed,cull=cull,stats=stats);elapsed=time.perf_counter()-start
        values.append((result,elapsed,stats))
    baseline,optimized=values
    assert all(np.array_equal(a,b) for a,b in zip(baseline[0],optimized[0]))
    rows.append({'seed':seed,'baseline_s':baseline[1],'optimized_s':optimized[1],'baseline_candidates':baseline[2][1],'optimized_candidates':optimized[2][1]})
    print('seed',seed,'baseline_s',baseline[1],'optimized_s',optimized[1],'candidates',baseline[2][1],optimized[2][1],flush=True)
b=np.median([r['baseline_s'] for r in rows]);o=np.median([r['optimized_s'] for r in rows]);before=sum(r['baseline_candidates'] for r in rows);after=sum(r['optimized_candidates'] for r in rows)
print('median_baseline_s',b,'median_optimized_s',o,'time_reduction_percent',100*(1-o/b),'candidates',before,after,'candidate_reduction_percent',100*(1-after/before))
Path('renderer/output116-benchmark.json').write_text(json.dumps({'rows':rows,'median_baseline_s':b,'median_optimized_s':o,'candidates_before':before,'candidates_after':after},indent=2))
