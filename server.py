"""
🚨 OFFLINE EMERGENCY CHAT SERVER
Real socket-based multi-user communication with ML message classification
Run this on one device, others connect via IP
"""

import socket
import json
import os
import sys
from datetime import datetime
import threading

# Add ml directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ml'))
from train_model import EmergencyClassifier

# ─────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────
HOST = '0.0.0.0'
PORT = 9911
MAX_CLIENTS = 50
BUFFER_SIZE = 4096
BANNER = """
╔══════════════════════════════════════════════════════╗
║      🚨  OFFLINE EMERGENCY MESH CHAT  🚨             ║
║         Socket-Based • ML-Powered • Multi-User       ║
╠══════════════════════════════════════════════════════╣
║  Commands:  /sos  /loc <text>  /status  /users       ║
║             /help  /quit  /name <username>           ║
╚══════════════════════════════════════════════════════╝
"""

def get_local_ip():
    """Get device's LAN IP"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '127.0.0.1'

class EmergencyServer:
    def __init__(self):
        self.clients = {}          # socket -> {name, ip, joined_at, sos_count}
        self.lock = threading.Lock()
        self.message_log = []
        self.sos_alerts = []
        self.running = False

        # Load or train ML model
        self.classifier = self._load_classifier()

    def _load_classifier(self):
        dataset_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset_500_messages.csv')
        model_path = os.path.join(os.path.dirname(__file__), 'ml', 'emergency_model.pkl')

        if os.path.exists(model_path):
            print("🤖 Loading pre-trained ML model...")
            clf = EmergencyClassifier.load(model_path)
            print(f"   Model ready! Accuracy: {clf.accuracy:.1%}")
            return clf
        else:
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset not found at {dataset_path}")
            print("🤖 Training ML model from dataset...")
            clf = EmergencyClassifier()
            clf.train(dataset_path)
            clf.save(model_path)
            print(f"   Model trained and saved at {model_path}")
            return clf

    def start(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((HOST, PORT))
        self.server_socket.listen(MAX_CLIENTS)
        self.running = True

        local_ip = get_local_ip()
        print(f"\n{'='*54}")
        print(f"  🟢 SERVER ONLINE")
        print(f"  📡 Local IP  : {local_ip}")
        print(f"  🔌 Port      : {PORT}")
        print(f"  🤖 ML Model  : Ready ({self.classifier.accuracy:.1%} accuracy)")
        print(f"  📋 Connect   : python client.py {local_ip}")
        print(f"{'='*54}\n")

        threading.Thread(target=self._accept_loop, daemon=True).start()
        self._server_console()

    def _accept_loop(self):
        while self.running:
            try:
                client_socket, addr = self.server_socket.accept()
                threading.Thread(target=self._handle_client, args=(client_socket, addr), daemon=True).start()
            except Exception:
                break

    def _handle_client(self, client_socket, addr):
        username = f"User_{addr[1]}"
        with self.lock:
            self.clients[client_socket] = {
                'name': username,
                'ip': addr[0],
                'port': addr[1],
                'joined_at': datetime.now().isoformat(),
                'sos_count': 0,
                'message_count': 0
            }

        welcome = self._make_packet('SERVER', 'SYSTEM', {
            'message': f"Welcome! You are {username}. Use /name <username> to set name. /help for commands.",
            'online_count': len(self.clients),
            'server_ip': get_local_ip()
        })
        self._send_to(client_socket, welcome)

        self._broadcast(self._make_packet('SERVER', 'JOIN', {
            'user': username,
            'online': len(self.clients),
            'message': f"🟢 {username} joined ({len(self.clients)} online)"
        }), exclude=client_socket)

        print(f"[+] {username} connected from {addr[0]}:{addr[1]}")

        buffer = ''
        while True:
            try:
                data = client_socket.recv(BUFFER_SIZE).decode('utf-8', errors='replace')
                if not data:
                    break
                buffer += data
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    if line.strip():
                        self._process_message(client_socket, line.strip())
            except Exception:
                break

        self._disconnect_client(client_socket, username)

    def _process_message(self, client_socket, raw):
        user_info = self.clients.get(client_socket, {})
        username = user_info.get('name', 'Unknown')

        try:
            packet = json.loads(raw)
            msg_text = packet.get('message', '')
            is_offline = packet.get('offline', False)   # flagged by client queue
        except json.JSONDecodeError:
            msg_text = raw
            is_offline = False

        if msg_text.startswith('/'):
            self._handle_command(client_socket, username, msg_text)
            return

        classification = self.classifier.classify(msg_text)
        with self.lock:
            self.clients[client_socket]['message_count'] += 1
            if classification['category'] in ('SOS', 'MEDICAL', 'emergency'):
                self.clients[client_socket]['sos_count'] += 1

        # Use original queued timestamp if present, else now
        queued_at = packet.get('queued_at', '') if isinstance(packet, dict) else ''
        timestamp = datetime.now().strftime('%H:%M:%S')
        display_time = f"{queued_at}(queued)" if is_offline and queued_at else timestamp

        packet = self._make_packet(username, 'CHAT', {
            'message': msg_text,
            'timestamp': display_time,
            'classification': classification,
            'sender_ip': user_info.get('ip', '?'),
            'offline': is_offline          # pass the flag through to all clients
        })

        self.message_log.append({
            'time': timestamp,
            'user': username,
            'message': msg_text,
            'category': classification['category'],
            'priority': classification['priority'],
            'offline': is_offline
        })

        if classification['category'] in ('SOS', 'MEDICAL', 'emergency'):
            self.sos_alerts.append({
                'time': timestamp,
                'user': username,
                'message': msg_text,
                'ip': user_info.get('ip', '?'),
                'category': classification['category']
            })
            print(f"\n[SOS ALERT] from {username}: {msg_text}")

        self._broadcast(packet)
        offline_tag = " [QUEUED]" if is_offline else ""
        print(f"[{timestamp}]{offline_tag} [{classification['category']}] {username}: {msg_text}")

    def _handle_command(self, client_socket, username, cmd):
        parts = cmd.strip().split(' ', 1)
        command = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ''

        if command == '/name' and arg:
            old_name = username
            with self.lock:
                self.clients[client_socket]['name'] = arg
            self._broadcast(self._make_packet('SERVER', 'RENAME', {
                'old': old_name,
                'new': arg,
                'message': f"✏️ {old_name} is now {arg}"
            }))
        elif command == '/sos':
            sos_msg = arg or "EMERGENCY - NEED IMMEDIATE HELP"
            self._broadcast(self._make_packet(username, 'SOS', {
                'message': f"🆘🆘🆘 SOS: {sos_msg} 🆘🆘🆘",
                'timestamp': datetime.now().strftime('%H:%M:%S'),
                'classification': {'category': 'SOS', 'label': '🆘 SOS / DISTRESS',
                                   'priority': 'critical', 'color': '#FF0000', 'confidence': 100.0},
                'sender_ip': self.clients.get(client_socket, {}).get('ip', '?')
            }))
            print(f"\n🆘🆘🆘 SOS FROM {username}: {sos_msg}")
        elif command == '/loc':
            location = arg or "Location not specified"
            self._broadcast(self._make_packet(username, 'LOCATION', {
                'message': f"📍 LOCATION: {location}",
                'timestamp': datetime.now().strftime('%H:%M:%S'),
                'classification': {'category': 'LOCATION', 'label': '📍 LOCATION UPDATE',
                                   'priority': 'high', 'color': '#FF8C00', 'confidence': 100.0},
                'sender_ip': self.clients.get(client_socket, {}).get('ip', '?')
            }))
        elif command == '/users':
            with self.lock:
                users = [f"  • {i['name']} ({i['ip']}) - {i['message_count']} msgs"
                         for i in self.clients.values()]
            self._send_to(client_socket, self._make_packet('SERVER', 'INFO', {'message': "👥 Online Users:\n" + '\n'.join(users)}))
        elif command == '/status':
            with self.lock:
                count = len(self.clients)
            self._send_to(client_socket, self._make_packet('SERVER', 'STATUS', {
                'message': f"📊 Online: {count} users | Messages: {len(self.message_log)} | SOS: {len(self.sos_alerts)}",
                'online': count,
                'total_messages': len(self.message_log),
                'sos_count': len(self.sos_alerts)
            }))
        elif command == '/help':
            help_text = """📋 COMMANDS:
  /name <name>   - Set your username
  /sos [message] - Broadcast SOS
  /loc <text>    - Share location
  /users         - List online users
  /status        - Network status
  /help          - Show this help
  /quit          - Disconnect"""
            self._send_to(client_socket, self._make_packet('SERVER', 'HELP', {'message': help_text}))
        elif command == '/quit':
            client_socket.close()

    def _disconnect_client(self, client_socket, username):
        with self.lock:
            if client_socket in self.clients:
                del self.clients[client_socket]
        try:
            client_socket.close()
        except Exception:
            pass
        self._broadcast(self._make_packet('SERVER', 'LEAVE', {
            'user': username,
            'online': len(self.clients),
            'message': f"🔴 {username} left ({len(self.clients)} remaining)"
        }))
        print(f"[-] {username} disconnected")

    def _make_packet(self, sender, msg_type, data):
        return json.dumps({'sender': sender, 'type': msg_type, **data}) + '\n'

    def _send_to(self, client_socket, data):
        try:
            client_socket.send(data.encode('utf-8'))
        except Exception:
            pass

    def _broadcast(self, data, exclude=None):
        with self.lock:
            clients = list(self.clients.keys())
        for sock in clients:
            if sock != exclude:
                self._send_to(sock, data)

    def _server_console(self):
        print("Server console active. Commands: users, sos-log, broadcast <msg>, quit")
        while self.running:
            try:
                cmd = input('server> ').strip()
                if not cmd:
                    continue
                if cmd == 'users':
                    with self.lock:
                        print(f"\n👥 {len(self.clients)} online:")
                        for info in self.clients.values():
                            print(f"  • {info['name']} @ {info['ip']} ({info['message_count']} msgs)")
                elif cmd == 'sos-log':
                    print(f"\n🆘 SOS Log ({len(self.sos_alerts)} alerts):")
                    for a in self.sos_alerts[-10:]:
                        print(f"  [{a['time']}] {a['user']}: {a['message']}")
                elif cmd.startswith('broadcast '):
                    msg = cmd[10:]
                    self._broadcast(self._make_packet('🔴 SERVER', 'BROADCAST', {
                        'message': msg,
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'classification': {'category': 'STATUS', 'label': '📢 Broadcast',
                                           'priority': 'high', 'color': '#FFD700', 'confidence': 100.0}
                    }))
                    print(f"Broadcasted: {msg}")
                elif cmd == 'quit':
                    self.running = False
                    self.server_socket.close()
                    print("Server shutting down...")
                    break
            except (KeyboardInterrupt, EOFError):
                break

if __name__ == '__main__':
    print(BANNER)
    EmergencyServer().start()
