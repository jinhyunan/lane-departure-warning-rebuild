# From lane detection to lane-departure warnings

[한국어 영상](full-ko.mp4) · [English film](full-en.mp4) · [Portfolio player](https://jinhyun-an.dev/ldw/#warning-replay)

| 한국어 | 장면 | English | Chapter |
|---|---|---|---|
| 0:00 | 기하학에서 출발 | 0:00 | Geometry in 2013 |
| 0:27 | 좌표 회귀 | 0:35 | Coordinate regression |
| 0:56 | RowCNN | 1:13 | RowCNN |
| 1:36 | ResNet-18과 시간 정보 | 2:02 | ResNet-18 and time |
| 2:28 | 위치 확률 지도 | 3:03 | Lane heatmaps |
| 3:08 | 다섯 실험 | 3:52 | Five Git experiments |
| 3:38 | 동시 주행 비교 | 4:21 | Synchronized road comparison |
| 3:48 | 시험 결과와 결론 | 4:32 | Held-out lane results |
| 4:08 | 예비 시험 | 4:52 | Pilot study |
| 5:24 | 외부 시험 · 1,000개 로그 | 6:25 | External audit · 1,000 logs |
| 6:23 | 동시 비교와 최종 결론 | 7:33 | Final comparison and verdict |

The synchronized road replay compares the baseline and round-three detector on identical Udacity frames. The warning audit holds detector weights fixed and varies the alert rule. Over 72 min 58 s of independent negative reference, new onsets fell from 683 to 275, while matched mapped approaches fell from 89 to 61 of 141. The approach reference describes mapped distance. Driver intent requires separate labels.

[2013 paper](../../../source/2026-04-22_lane_departure_warning_algorithm_final.pdf) · [Five heatmap experiments](../../../modern_rebuild/data/experiments/heatmap_five) · [Warning audit, definitions and provenance](../../../modern_rebuild/data/experiments/warning_external)
