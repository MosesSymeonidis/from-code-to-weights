"""Extract device kernel totals and host-side launch counts from Kineto traces."""
from collections import Counter
import json
import tarfile

from summarize import HERE,write_csv


def summarize():
    rows = []
    kernels = []
    with tarfile.open(HERE/'remote/gpu_traces.tar.gz','r:gz') as archive:
        for file in archive:
            if not file.name.endswith('.trace.json'):
                continue
            events = json.load(archive.extractfile(file))['traceEvents']
            by_class = Counter()
            by_name = Counter()
            kernel_intervals = []
            for event in events:
                duration = event.get('dur',0)
                if event.get('cat')=='kernel' and duration>0:
                    by_class['kernel_count'] += 1
                    by_class['kernel_us'] += duration
                    by_name[event['name']] += duration
                    kernel_intervals.append((event['ts'],event['ts']+duration))
                elif event.get('cat') in ('cuda_runtime','cuda_driver'):
                    if 'Launch' in event['name']:
                        by_class['launch_calls'] += 1
                    by_class['cuda_api_us'] += duration
                elif event.get('cat')=='gpu_memcpy':
                    by_class['device_memcpy_us'] += duration
            end = None
            occupied = 0
            for start,stop in sorted(kernel_intervals):
                occupied += max(0,stop-max(start,start if end is None else end))
                end = stop if end is None else max(end,stop)
            span = end-min(a for a,b in kernel_intervals) if kernel_intervals else 0
            rows.append(dict(trace=file.name,**by_class,kernel_union_us=occupied,kernel_span_us=span,
                             kernel_fraction_of_span=occupied/span if span else None))
            kernels.extend(dict(trace=file.name,rank=rank,name=name,kernel_us=duration)
                           for rank,(name,duration) in enumerate(by_name.most_common(10),1))
    write_csv('profile_summary.csv',rows)
    write_csv('profile_top_kernels.csv',kernels)


if __name__=='__main__':
    summarize()
