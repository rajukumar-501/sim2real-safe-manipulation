# Safe manipulation benchmark

Backend: `kinematic`, 150 demos per policy, 50 eval episodes, runtime 73 s

| condition                  |   success_rate |   collision_rate |   final_dist_mm_median |   min_tcp_z_mm |   peak_joint_speed_rad_s |   mean_steps |   floor_interventions_per_ep |
|:---------------------------|---------------:|-----------------:|-----------------------:|---------------:|-------------------------:|-------------:|-----------------------------:|
| A expert                   |           1    |              0   |                 14.759 |         29.681 |                    1.211 |        61.02 |                       nan    |
| B BC k=5, no filter        |           0.88 |              0   |                 16.64  |         11.01  |                    1.246 |        78.36 |                       nan    |
| C BC k=5 + filter          |           0.9  |              0   |                 16.596 |         23.129 |                    1.117 |        75.9  |                         0    |
| D BC k=1 + filter          |           0.72 |              0   |                 17.42  |          6.834 |                    1.094 |        86.88 |                         2.8  |
| E BC k=5 no-DART + filter  |           0.68 |              0   |                 16.789 |          8.995 |                    1.155 |        81.64 |                         2.94 |
| F BC k=5 no-DR + filter    |           0    |              0   |                730.736 |         13.266 |                    1.402 |       120    |                         0.32 |
| G BC k=5 stress, no filter |           0.48 |              0.1 |                 23.434 |        -51.971 |                    1.627 |       101.42 |                       nan    |
| H BC k=5 stress + filter   |           0.46 |              0   |                 24.939 |          7.065 |                    1.523 |       102.52 |                         2.08 |

![benchmark](manip_benchmark.png)