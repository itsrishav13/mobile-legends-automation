# MOBA Restaurant helper

Automated ADB + OpenCV + Tesseract bot for the **Undersea Restaurant** mini-game in *Moba Legends: 5v5! / Mobile Legends: Bang Bang* (`com.mobiin.gp`). It reads the live round timer, detects customer order cards and counter stock, prioritizes urgent/Rush orders, cooks dishes proactively while avoiding already-full stations, and drags completed dishes to customers.

## Features

- **Full-band order detection** — locates order icons across the customer lane with border-trimmed templates, handling Rush orders (`10%` red cards) and shifted lanes
- **Multi-item serving (`--serve-all`)** — drags every ready item in the highest-priority order directly from its occupied counter slot
- **Per-food stock tracking** — checks exact burger, chicken, fries, pizza, cola, and ice cream slots via calibrated HSV rules
- **Smart cooking (`--smart-cook`)** — prioritizes dishes ordered by waiting customers, tops up empty counter slots, collects finished items from grill/fryer/oven, and pairs pizza toppings (`onion` + `sausage`) before crust plates
- **Trained station model** — nearest-example classifier (`station_model.npz`) for grill cells, fryer baskets, and pizza oven shelves, with HSV fallback
- **Safety cutoff** — optionally returns to the Android home screen at `--stop-at` seconds remaining (default: `0`, disabled)

## Start

Connect the phone with USB debugging enabled and open the Undersea Restaurant event page. Start the round manually on the phone, then run:

```powershell
python auto_undersea_restaurant.py --dry-run
```

Dry run captures frames and logs detections without tapping. To run the bot live during an active round:

```powershell
python auto_undersea_restaurant.py
```

The script will not start a round or spend a ticket. Press `Ctrl+C` to stop.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dry-run` | off | Log detections without sending taps |
| `--autocook-only` | off | Only cook; don't serve customers |
| `--threshold` | `0.75` | Base template confidence (`0..1`) |
| `--stop-at` | `0` | Minimize the game with this many seconds remaining (`0` disables cutoff) |
| `--capture-every` | `10` | Save an active-round frame every N seconds (`0` disables) |
| `--smart-cook` / `--no-smart-cook` | on | Smart continuous cooking vs legacy tap list |
| `--serve-all` / `--no-serve-all` | on | Serve all ready items in priority order vs single item per frame |
| `--start` | off | Tap `Start` automatically if currently on the event lobby screen |
| `--plan-a` | off | Auto-start, cook continuously without serving, and run full round (`--start --autocook-only --stop-at 0`) |
| `--ocr-payout` | off | OCR order card payouts each frame (slower) |

## Station model & testing

Rebuild `station_model.npz` from the labeled gameplay screenshots:

```powershell
python train_station_model.py
```

Run the offline verification suite against the saved screenshots:

```powershell
python test_offline.py
```

## Install

Install Python dependencies with:

```powershell
python -m pip install -r requirements.txt
```

On Windows, Tesseract OCR is installed separately; the script looks for `C:\Program Files\Tesseract-OCR\tesseract.exe`.
