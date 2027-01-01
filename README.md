# StaffViz

Factory cameras ke teen pilots, ek hi platform par.

| Pilot | Folder | Haalat |
|---|---|---|
| 1. Workstation activity (idle / away) | `staffviz/pilots/workstation` | Recorded video par chalta hai |
| 2. Tool return | `staffviz/pilots/tool_return` | Shuru nahi hua |
| 3. Process aur scrap | `staffviz/pilots/process_scrap` | Shuru nahi hua |

Alert sirf ek **candidate** hai. Faisla supervisor karta hai. Face recognition aur audio istemal nahi hote.

## vast.ai par chalana

**1. Machine:** PyTorch template, 8 GB ya zyada GPU memory, 30 GB disk.

**2. Apne PC se files bhejein** (PowerShell, PORT aur HOST vast.ai ke Connect button se):

```powershell
scp -P PORT staffviz.zip root@HOST:/workspace/
scp -P PORT "C:\path\to\video.mp4" root@HOST:/workspace/ch12.mp4
ssh -p PORT root@HOST
```

**3. Machine par:**

```bash
cd /workspace
python3 -m zipfile -e staffviz.zip .
cd staffviz
bash setup_gpu.sh
bash run_ch12.sh /workspace/ch12.mp4
```

**4. Nateeja apne PC par layein** (nayi PowerShell window):

```powershell
scp -P PORT -r root@HOST:/workspace/staffviz/output .
```

`output\report.html` browser mein kholein.

**5. Kaam khatam ho to vast.ai ki machine Destroy karein,** taake video wahan na rahe aur paise na kattein.

## Output

| File | Kya hai |
|---|---|
| `report.html` | Har station ki timeline aur har alert ki tasveer |
| `preview.mp4` | Video jis par zones aur states bani hain |
| `events.jsonl` | Alerts, StaffViz ke event format mein |
| `timeline.csv` | Har station ki state, har frame par |
| `summary.json` | AI ki raftaar aur GPU memory |
| `detections.jsonl.gz` | AI ka nateeja, rules dobara azmane ke liye |

## Rules badal kar GPU ke baghair dobara chalana

`config/ch12_test.yaml` mein number badlein, phir:

```bash
python -m staffviz.pilots.workstation.run --config config/ch12_test.yaml --video ch12.mp4 \
  --start 2026-11-18T15:00:54+05:00 --detections output/detections.jsonl.gz --out output2
```

## Live camera

```bash
python -m staffviz.pilots.workstation.run --config config/site.yaml --camera "rtsp://USER:PASS@IP:554/..." --live-view 8090
```

Connection toote to khud dobara jurta hai. Jab tak camera band ho, state `unclear` hoti hai, `away` nahi. Live view dekhne ke liye: `ssh -p PORT root@HOST -L 8090:localhost:8090`, phir browser mein `http://localhost:8090`.

## Naya station ya nayi site

`config/site_example.yaml` copy karein. `area` wo jagah hai jahan kaam karte waqt worker ki **kamar** hoti hai, poora desk nahi. Points 0 se 1 tak hain, (0,0) upar baen kona hai.

## States

`working` kaam · `still` harkat nahi, waqt gin raha hai · `idle` alert · `empty` khali, waqt gin raha hai · `away` alert · `machine_wait` machine ka intezar · `unclear` saaf nahi · `off` shift se bahar ya break

## Accuracy naapna

Video dekh kar `labels/*.csv` mein asal waqt likhein, phir `python -m staffviz.evaluate --help`. Acceptance ke liye precision aur recall dono kam az kam 90% chahiye, aisi video par jo zones aur settings banane mein istemal na hui ho.

## License

Ultralytics YOLO ka free license AGPL-3.0 hai. Client ko commercial delivery se pehle us ka license lein ya `platform/detector.py` mein doosra model lagayein.
