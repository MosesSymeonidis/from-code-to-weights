# BenchPilot Open Datasets

This repository contains datasets of exported application and utilization metrics from experiments conducted to observe how co-locating multiple workloads impacts their performance, while also creating an application profile for each workload.

As mentioned, the datasets are divided into two categories: application metrics and utilization metrics. All datasets are provided in CSV format.

## Datasets Naming Convetion
The naming conventions of the datasets are as follows:
- Application metrics: <code><app_name>.csv</code>
- Utilization metrics: <code><appName1_appName2_appName3_resource>.csv</code>

\* For the utilization metrics, files with multiple workload names separated by underscores ("_") indicate that the workloads were deployed on the same node simultaneously for that experiment.
We can have up to three applications at the same time.

## Applications & their Naming Format
The applications' naming format follows this structure:
|Short Name|Full Name|Application Collected Metric|Service Names|Target Util to Stress|
|----------|---------|----------------------------|-------------|---------------------|
|stm|marketing-campaign / Yahoo Streaming Benchmark - Storm / Streaming Analytics|# of application latency|engine-worker|Network & CPU|
|mdb|Mongodb / Database|Sum of Operations Executed (Get, Insert, Update, Delete)|database|CPU|
|mlN|MLPerf using NCNN|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU|
|mlO|MLPerf using ONNX|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU|
|mlTF|MLPerf using Tensorflow|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU|
|mlNStr|MLPerf using NCNN - but receives batches of images from a server|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU & Network|
|mlOStr|MLPerf using ONNX - but receives batches of images from a server|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU & Network|
|mlTFStr|MLPerf using Tensorflow - but receives batches of images from a server|Sum of Queries (Images) that were inferenced|MlPerf_worker|CPU & Network|
|IP3|IPerf3 - Network Stressor|-|simple|Network|
|scpu|Stress CPU|-|simple|CPU|
|svm|Stress VM|-|simple|CPU & Memory|
|sio|Stress I\O|-|simple|CPU & Disk|

## Resource / Infractructure Description
The description of the resources goes as following:
|Short Name|Full Name|CPU|RAM|Storage|
|----------|---------|---|---|-------|
|rpi|Raspberry Pi / raspberrypi|ARM Cortex-A72@1.5GHz|4GB|29GB|
|nc1|NC1 - Small Server|12cores@3.47GHz|12GB|275GB|
|nc8|NC8 - Medium Server|16cores@2.4GHz|71GB|275GB|
|nc12|NC12 - Big Server|48cores@2.50GHz|173GB|275GB|


## Extra Information
- Inside the **Application Metrics** folder, there is an **original** subfolder that contains the raw log files of the workloads in JSON format. These files represent the original source from which the application metrics were extracted.  
- Inside the **Utilization Metrics** folder, there is an **energy_summary** subfolder that contains a summary of the energy profiles of the workloads for each device.  