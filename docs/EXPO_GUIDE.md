# CrowdSense expo guide

## Before the expo

1. **Test on the expo laptop.** Double-click `start.bat`. The first start trains the arrival model
   and runs the early-warning study (about a minute). Then open http://127.0.0.1:5000.
2. **Analyse one video at home with internet**, so the YOLOv8 weights are downloaded. After that the
   whole demo works offline.
3. **Record your own footage** (this makes the camera part convincing):
   - Where: a busy college corridor, canteen queue, fest entry or a staircase at class change.
   - Camera: as **high** as possible (first-floor railing), looking **down and along** the crowd.
     Keep the phone still. 1-3 minutes, landscape .mp4.
   - Make sure the floor shows something of known size (tiles, a marked lane, two pillars). Measure it.
   - Ask permission and avoid face close-ups.
4. In the dashboard: *Camera* → *FOB-1 overhead camera* → upload a frame or the video → **Calibrate
   camera** (click the 4 corners, type the size) → analyse the video again. Check the people/m²,
   speed and counter-flow numbers look sensible.
5. Optional: set up a **Telegram bot** (@BotFather) and enable it under *Alert channels*, so the alert
   arrives on your phone in front of the judges.
6. Print the **incident report** (`/report`, Ctrl+P) after a demo run as a handout.

## 4-minute demo script

1. **Problem (30 s).** "In 2025 India had eight major stampedes and more than 100 deaths. At New Delhi
   station 18 people died on a footbridge after a platform announcement. Every one of these had
   minutes of warning: one choke point filling faster than it could empty. CCTV shows the crowd now.
   We show what happens in the next 15 minutes and what to do about it."
2. **Hero scenario (60 s).** Select *Station: last-minute platform change* → **Start**. Point at the
   3D view: the footbridge is safe. At minute 5 the announcement comes: status jumps to **DANGER**
   while density is still under 3 people/m². Point at *Time to critical* ("about 12 minutes, 97%
   chance") and the purple uncertainty band on the chart.
   "A normal density alarm would only fire at minute 9, and the crush happens at minute 18."
3. **The decision (40 s).** Show *Recommended actions*: "We tried every action on the same 300
   futures." Press **Apply** on *Hold people back: Concourse to FOB*. The forecast drops below the red
   line. Show that the alert with this action also went to the steward's phone (Telegram).
4. **The trade-off (20 s).** Scroll to *Arrivals and entry gate*: "Holding people inside creates a
   queue outside. XGBoost forecasts arrivals from the train schedule, and this table says how many
   screening lanes keep that wait short."
5. **Real data (50 s).** *Camera* panel: upload your footage. Point at the green boxes, the orange
   zone drawn on the floor and the counting line. "We calibrated the camera to the floor, so this is
   real people per square metre, not people per frame. Tracking gives walking speed, counter-flow
   and stop-and-go waves: warning signs that come before high density." The zone in the table now
   says **📷 camera**: the forecast is running on measured data.
6. **Proof (30 s).** Scroll to *Does it work?*: 11 minutes of warning versus 6.5 for a density alarm,
   fewer false alarms, 18 of 20 crushes prevented in the model. "These are results on our model,
   and the next step is validating on real event footage."
7. **Close (10 s).** "It runs on a laptop, uses existing CCTV, and stores only counts, never faces."

## Questions judges are likely to ask

**Is this real data?**
The crowd model and arrival data are simulated, because minute-by-minute crowd data from real
stampedes is not public. The camera part works on real footage (we show our own recording). Every
camera count corrects the model, so it can be calibrated on real events. *Say this openly.*

**What is new compared with CCTV crowd counting?**
Counting shows the present. We (1) forecast 15 minutes ahead with a probability and a time,
(2) model how zones feed each other (a full footbridge is caused by the stairs and the concourse),
and (3) test every possible action on the same futures to recommend the best one.

**Why does the forecast warn so early?**
It sees *flows*, not just density: after the announcement more people enter the footbridge than its
stairs can drain, so the model knows it will fill up even though it looks fine right now. It does
**not** know about the announcement in advance; there is a test that checks this.

**What is Monte Carlo here?**
We copy the current state 300 times, give each copy slightly different arrivals and path capacities
(nobody knows them exactly), and run each 15 minutes ahead. The share of copies that reach 5
people/m² is the probability; when they reach it is the time to critical.

**Why 5 people per m²?**
Crowd-safety research puts serious crush risk at around 5 people/m² and above, where people can no
longer move independently. At 6 nobody moves.

**How do you get people per m² from a camera at an angle?**
A one-time calibration: click four corners of a floor rectangle of known size. That gives a
homography that maps any floor point in the image to metres. Each person's feet are mapped to the
floor, so we know exactly who stands inside the zone and the zone's true area.

**YOLO cannot see everyone in a dense crowd.**
Correct, and that is exactly the dangerous range. Above 2 people/m² the system switches to a CSRNet
density map (a network that estimates how many people are in each pixel area) when its weights are
installed, and otherwise marks the count as a lower bound.

**What are counter-flow and stop-and-go?**
Two streams pushing in opposite directions through one stair, and walking speed that keeps
collapsing and recovering. Both were seen in crowd disasters before density became critical, so we
measure them from the tracks and raise the status.

**Why XGBoost for arrivals?**
The inputs are a small table (recent arrivals, time of day, people due on the next trains). Boosted
trees are strong on that, train in seconds on a laptop and are easy to explain. It is about 35-40%
more accurate than assuming arrivals stay the same.

**Could the advice make things worse?**
Every recommendation is only shown if it lowers the modelled risk, and the same random futures are
used for every option so luck cannot make a bad action look good. Holding people back also has a
cost (the outside queue), which the gate panel shows.

**Privacy?**
Only counts, densities and anonymous track geometry leave the camera step. No faces, no identities,
nothing sent to the cloud.

**What would it take to deploy?**
Existing CCTV, one laptop or server per control room, a one-time camera calibration and a venue map.
Then calibrating capacities on a few real events and validating warning time.
