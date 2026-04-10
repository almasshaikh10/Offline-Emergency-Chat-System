"""
🚀 EMERGENCY MESH CHAT - MASTER LAUNCHER
Trains ML model, starts server + web dashboard together
"""

import os
import sys
import threading
import time
import socket

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, 'ml'))

BANNER = """
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   🚨  OFFLINE EMERGENCY MESH CHAT SYSTEM  🚨             ║
║                                                          ║
║   ✅  Real Socket Communication (Multi-Device)           ║
║   🤖  ML Message Classification (Naive Bayes + TF-IDF)  ║
║   🆘  SOS Alert System                                   ║
║   📍  Location Broadcasting                              ║
║   👥  Multi-User Support (50 concurrent)                 ║
║   🌐  Web Dashboard (Browser Monitoring)                 ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '127.0.0.1'


def train_ml_model():
    """Train and save ML model"""
    from train_model import EmergencyClassifier
    model_path = os.path.join(BASE_DIR, 'ml', 'emergency_model.pkl')
    dataset_path = os.path.join(BASE_DIR, 'data', 'emergency_dataset.csv')

    if os.path.exists(model_path):
        print("✅ ML Model already trained (delete emergency_model.pkl to retrain)")
        clf = EmergencyClassifier.load(model_path)
        print(f"   Accuracy: {clf.accuracy:.1%} | Categories: SOS, MEDICAL, LOCATION, RESOURCE, STATUS, GENERAL")
        return

    print("🤖 Training ML model from emergency dataset...")
    clf = EmergencyClassifier()
    acc = clf.train(dataset_path)
    clf.save(model_path)
    print(f"✅ Model trained! Accuracy: {acc:.1%}")


def run_integrated():
    """Run server with integrated dashboard"""
    import importlib.util

    # Patch dashboard state into server
    from dashboard import DASHBOARD_STATE, run_dashboard

    # Import server
    spec = importlib.util.spec_from_file_location("server", os.path.join(BASE_DIR, 'server.py'))
    server_mod = importlib.util.module_from_spec(spec)

    # Monkey-patch server to update dashboard state
    original_log = None

    # Start dashboard in thread
    dash_thread = threading.Thread(
        target=run_dashboard,
        args=(DASHBOARD_STATE,),
        daemon=True
    )
    dash_thread.start()

    # Start server
    spec.loader.exec_module(server_mod)
    server = server_mod.EmergencyServer()

    # Hook server state into dashboard
    def patched_broadcast(data, exclude=None):
        import json
        try:
            pkt = json.loads(data.strip())
            if pkt.get('type') == 'CHAT' and 'classification' in pkt:
                clf = pkt['classification']
                DASHBOARD_STATE['messages'].append({
                    'time': pkt.get('timestamp', ''),
                    'user': pkt.get('sender', '?'),
                    'message': pkt.get('message', ''),
                    'category': clf.get('category', 'GENERAL'),
                    'priority': clf.get('priority', 'low')
                })
                # Keep last 200 messages
                if len(DASHBOARD_STATE['messages']) > 200:
                    DASHBOARD_STATE['messages'] = DASHBOARD_STATE['messages'][-200:]

                if clf.get('category') in ('SOS', 'MEDICAL'):
                    DASHBOARD_STATE['sos_alerts'].append({
                        'time': pkt.get('timestamp', ''),
                        'user': pkt.get('sender', '?'),
                        'message': pkt.get('message', ''),
                        'ip': pkt.get('sender_ip', '?'),
                        'category': clf.get('category')
                    })

            # Update user list and online count
            with server.lock:
                DASHBOARD_STATE['online'] = len(server.clients)
                DASHBOARD_STATE['users'] = [
                    {'name': info['name'], 'ip': info['ip'], 'message_count': info['message_count']}
                    for info in server.clients.values()
                ]
                DASHBOARD_STATE['sos_alerts'] = server.sos_alerts
                DASHBOARD_STATE['server_ip'] = get_local_ip()
        except Exception:
            pass

        # Call original
        original_broadcast(data, exclude)

    original_broadcast = server._broadcast
    server._broadcast = patched_broadcast
    DASHBOARD_STATE['server_ip'] = get_local_ip()

    server.start()


def main():
    print(BANNER)

    local_ip = get_local_ip()

    print("=" * 60)
    print("  STEP 1: Training ML Model")
    print("=" * 60)
    train_ml_model()

    print("\n" + "=" * 60)
    print("  STEP 2: Starting Emergency Network")
    print("=" * 60)

    print(f"\n  🌐 Dashboard : http://{local_ip}:8080")
    print(f"  📡 Chat Port : {local_ip}:9911")
    print(f"\n  TO CONNECT FROM ANOTHER DEVICE:")
    print(f"     python client.py {local_ip}")
    print(f"\n  WEB DASHBOARD:")
    print(f"     Open http://{local_ip}:8080 in any browser")
    print("=" * 60 + "\n")

    run_integrated()


if __name__ == '__main__':
    main()
