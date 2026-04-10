# 🚨 Offline Emergency Mesh Chat System

A fully offline, socket-based emergency communication system with real ML message classification, SOS alerts, location sharing, multi-user support, and a web dashboard.

---

## 🏗️ Architecture

```
emergency_chat/
├── launch.py              ← Master launcher (start here)
├── server.py              ← Socket server (multi-user, ML-powered)
├── client.py              ← Terminal client (color-coded UI)
├── dashboard.py           ← Web dashboard (browser monitoring)
├── data/
│   └── emergency_dataset.csv   ← 90+ labeled training samples
└── ml/
    ├── train_model.py     ← TF-IDF + Naive Bayes classifier
    └── emergency_model.pkl     ← Saved model (auto-generated)
```

---

## 🤖 Machine Learning

**Algorithm:** Multinomial Naive Bayes with TF-IDF vectorization  
**No external ML libraries** — fully custom implementation (pure Python)

### Message Categories:
| Category | Priority | Example |
|----------|----------|---------|
| 🆘 SOS | CRITICAL | "Help I am trapped" |
| 🏥 MEDICAL | CRITICAL | "Patient needs CPR" |
| 📍 LOCATION | HIGH | "I am at 28.7N 77.1E" |
| 📦 RESOURCE | HIGH | "Need water and food" |
| 📊 STATUS | MEDIUM | "All safe, 15 survivors" |
| 💬 GENERAL | LOW | "Anyone on channel?" |

**Training data:** 90+ samples across 6 categories  
**Accuracy:** ~85-95% depending on train/test split

---

## 🚀 Quick Start

### Option 1: Full System (Server + Dashboard)
```bash
python launch.py
```

### Option 2: Server Only
```bash
python server.py
```

### Option 3: Client (connect to server)
```bash
# On same machine:
python client.py

# Connect to another device on LAN:
python client.py 192.168.1.100

# Custom port:
python client.py 192.168.1.100 9911
```

### Option 4: Web Dashboard Only (demo mode)
```bash
python dashboard.py
# Open http://localhost:8080
```

---

## 💬 Client Commands

| Command | Description |
|---------|-------------|
| `/name <username>` | Set your display name |
| `/sos [message]` | Broadcast SOS alert (bypasses ML, always critical) |
| `/loc <location>` | Share your location text |
| `/users` | List all online users |
| `/status` | Network statistics |
| `/help` | Show all commands |
| `/quit` | Disconnect |

---

## 📡 Multi-Device Setup

```
Device A (Server)          Device B (Client)
──────────────────         ──────────────────
python launch.py           python client.py 192.168.1.X
                    
                    ↕ LAN (WiFi / Ethernet)
                    Port 9911 (chat)
                    Port 8080 (dashboard)
```

**Works without internet** — only requires devices on the same network.

---

## 🌐 Web Dashboard

Open `http://<server-ip>:8080` in any browser on the network.

Features:
- Live message feed with color-coded priorities
- SOS alert log with timestamps
- Online user list
- Category distribution chart
- Auto-refreshes every 3 seconds

---

## 🔧 Technical Details

- **Transport:** TCP Sockets (raw, no frameworks)
- **Protocol:** Newline-delimited JSON packets
- **ML:** Pure Python TF-IDF + Naive Bayes (no sklearn/numpy needed)
- **Concurrency:** One thread per client
- **Max clients:** 50 concurrent connections
- **Buffer:** 4096 bytes per receive

---

## 📊 Packet Format

```json
{
  "sender": "Rahul",
  "type": "CHAT",
  "message": "SOS trapped on roof",
  "timestamp": "14:32:01",
  "classification": {
    "category": "SOS",
    "label": "🆘 SOS / DISTRESS",
    "priority": "critical",
    "color": "#FF0000",
    "confidence": 94.2
  }
}
```

---

## 🆘 SOS System

When a message is classified as SOS or MEDICAL:
1. All clients receive a flashing red alert box
2. Terminal bell sounds (`\a`)
3. Alert is logged to SOS log
4. Dashboard highlights it in red
5. Server console prints immediate notification

---

*Built for the love of the game. 🎮*
