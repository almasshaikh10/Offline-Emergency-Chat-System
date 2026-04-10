"""
🚨 OFFLINE EMERGENCY CHAT CLIENT
Terminal UI with color-coded ML classification, SOS alerts, real-time messaging.

NEW IN THIS VERSION:
  ✅ Offline message queuing  — messages typed while disconnected are saved locally
  ✅ Auto-reconnect           — automatically retries connection every few seconds
  ✅ Offline queue flush      — queued messages are sent automatically on reconnect
  ✅ Local message log        — all messages saved to offline_messages.log
  ✅ /pending command         — view how many messages are queued offline
  ✅ /resend command          — manually trigger offline queue flush

Usage:
  python client.py                    # connect to localhost
  python client.py 192.168.1.100      # connect to LAN device
  python client.py 192.168.1.100 9911 # custom port
"""

import socket
import threading
import json
import sys
import os
import time
from datetime import datetime
from collections import deque

# ─── Connection defaults ──────────────────────────────────────────────────────
DEFAULT_HOST   = '127.0.0.1'
DEFAULT_PORT   = 9911
BUFFER_SIZE    = 4096

# ─── Offline queue config ─────────────────────────────────────────────────────
OFFLINE_QUEUE_FILE  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'offline_queue.json')
OFFLINE_LOG_FILE    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'offline_messages.log')
MAX_QUEUE_SIZE      = 200
RECONNECT_DELAY     = 5
MAX_RECONNECT_TRIES = 999

# ─── ANSI Colors ──────────────────────────────────────────────────────────────
class C:
    RESET     = '\033[0m'
    BOLD      = '\033[1m'
    RED       = '\033[91m'
    GREEN     = '\033[92m'
    YELLOW    = '\033[93m'
    BLUE      = '\033[94m'
    MAGENTA   = '\033[95m'
    CYAN      = '\033[96m'
    WHITE     = '\033[97m'
    ORANGE    = '\033[38;5;208m'
    GRAY      = '\033[90m'
    BG_RED    = '\033[41m'
    BG_YELLOW = '\033[43m'
    BG_GREEN  = '\033[42m'

PRIORITY_STYLES = {
    'critical': (C.BG_RED + C.WHITE + C.BOLD, 'SOS'),
    'high':     (C.ORANGE + C.BOLD,            'HIGH'),
    'medium':   (C.YELLOW,                     'MED'),
    'low':      (C.CYAN,                       'LOW'),
}

CATEGORY_COLORS = {
    'emergency':    C.RED + C.BOLD,
    'SOS':          C.RED + C.BOLD,
    'MEDICAL':      C.RED,
    'error_report': C.ORANGE,
    'LOCATION':     C.ORANGE,
    'instruction':  C.BLUE,
    'RESOURCE':     C.YELLOW,
    'STATUS':       C.BLUE,
    'gratitude':    C.GREEN,
    'general_chat': C.CYAN,
    'GENERAL':      C.CYAN,
}

BANNER = f"""
{C.RED}{C.BOLD}+======================================================+
|      EMERGENCY MESH CHAT CLIENT                      |
|      Offline-Ready  ML-Powered  Auto-Reconnect       |
+======================================================+
|  /sos [msg]  /loc <location>  /name <n>  /help       |
|  /pending    /resend          /quit                   |
+======================================================+{C.RESET}
"""


def clear_line():
    sys.stdout.write('\r\033[K')
    sys.stdout.flush()


def ts():
    return datetime.now().strftime('%H:%M:%S')


def log_to_file(entry: dict):
    try:
        with open(OFFLINE_LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')
    except Exception:
        pass


# ─── Offline Queue ────────────────────────────────────────────────────────────

class OfflineQueue:
    """
    Thread-safe queue persisted to a JSON file.
    Messages survive client restarts and are sent on reconnect.
    """

    def __init__(self, path=OFFLINE_QUEUE_FILE, maxsize=MAX_QUEUE_SIZE):
        self.path    = path
        self.maxsize = maxsize
        self.lock    = threading.Lock()
        self._queue  = deque(self._load(), maxlen=maxsize)

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []

    def _save(self):
        try:
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(list(self._queue), f, indent=2)
        except Exception:
            pass

    def push(self, packet: dict):
        with self.lock:
            self._queue.append(packet)
            self._save()

    def flush(self) -> list:
        with self.lock:
            items = list(self._queue)
            self._queue.clear()
            self._save()
        return items

    def peek(self) -> list:
        with self.lock:
            return list(self._queue)

    def __len__(self):
        with self.lock:
            return len(self._queue)


# ─── Main Client ─────────────────────────────────────────────────────────────

class EmergencyClient:
    def __init__(self, host, port):
        self.host          = host
        self.port          = port
        self.socket        = None
        self.running       = False
        self.connected     = False
        self.username      = 'Unknown'
        self.offline_queue = OfflineQueue()
        self._conn_lock    = threading.Lock()
        self._print_lock   = threading.Lock()
        self._reconnecting = False

    # ── Connection ────────────────────────────────────────────────────────────

    def _try_connect(self) -> bool:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(8)
            sock.connect((self.host, self.port))
            sock.settimeout(None)
            with self._conn_lock:
                self.socket    = sock
                self.connected = True
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False

    def _close_socket(self):
        with self._conn_lock:
            self.connected = False
            if self.socket:
                try:
                    self.socket.close()
                except Exception:
                    pass
                self.socket = None

    def _reconnect_loop(self):
        if self._reconnecting:
            return
        self._reconnecting = True
        attempt = 0
        while self.running and not self.connected:
            attempt += 1
            self._print(
                f"\n{C.YELLOW}Reconnecting... attempt {attempt} "
                f"(queued: {len(self.offline_queue)} msgs){C.RESET}"
            )
            if self._try_connect():
                self._print(f"\n{C.GREEN}Connected to {self.host}:{self.port}!{C.RESET}")
                self._reconnecting = False
                threading.Thread(target=self._receive_loop, daemon=True).start()
                self._flush_offline_queue()
                return
            time.sleep(RECONNECT_DELAY)
        self._reconnecting = False

    # ── Start ─────────────────────────────────────────────────────────────────

    def start(self):
        self.running = True
        pending = len(self.offline_queue)
        if pending:
            self._print(
                f"{C.YELLOW}[OFFLINE QUEUE] {pending} message(s) from a previous session will be sent on connect.{C.RESET}"
            )

        self._print(f"{C.YELLOW}Connecting to {self.host}:{self.port}...{C.RESET}")

        if self._try_connect():
            self._print(f"{C.GREEN}Connected!{C.RESET}\n")
            threading.Thread(target=self._receive_loop, daemon=True).start()
            self._flush_offline_queue()
        else:
            self._print(
                f"{C.RED}Server unreachable. Entering OFFLINE MODE.\n"
                f"Messages you type will be queued and sent automatically when server is back.{C.RESET}\n"
            )
            threading.Thread(target=self._reconnect_loop, daemon=True).start()

        self._send_loop()

    # ── Flush offline queue ───────────────────────────────────────────────────

    def _flush_offline_queue(self):
        queued = self.offline_queue.flush()
        if not queued:
            return
        self._print(
            f"\n{C.BG_GREEN}{C.WHITE}  Sending {len(queued)} queued offline message(s)...  {C.RESET}"
        )
        for packet in queued:
            packet['offline'] = True
            raw = json.dumps(packet) + '\n'
            if not self._raw_send(raw):
                self.offline_queue.push(packet)
                self._print(f"{C.RED}Queue flush interrupted. Remaining saved.{C.RESET}")
                break
            time.sleep(0.05)
        else:
            self._print(f"{C.GREEN}All queued messages sent successfully.{C.RESET}")

    # ── Receive ───────────────────────────────────────────────────────────────

    def _receive_loop(self):
        buf = ''
        while self.running and self.connected:
            try:
                data = self.socket.recv(BUFFER_SIZE).decode('utf-8', errors='replace')
                if not data:
                    raise ConnectionResetError("Server closed connection")
                buf += data
                while '\n' in buf:
                    line, buf = buf.split('\n', 1)
                    if line.strip():
                        self._display_packet(line.strip())
                time.sleep(0.01)
            except Exception as e:
                if self.running:
                    self._print(f"\n{C.RED}Connection lost: {e}{C.RESET}")
                self._close_socket()
                if self.running:
                    threading.Thread(target=self._reconnect_loop, daemon=True).start()
                break

    # ── Display ───────────────────────────────────────────────────────────────

    def _print(self, text):
        with self._print_lock:
            clear_line()
            print(text)
            if self.running:
                sys.stdout.write(f"{C.GREEN}you > {C.RESET}")
                sys.stdout.flush()

    def _display_packet(self, raw):
        try:
            packet = json.loads(raw)
        except json.JSONDecodeError:
            self._print(f"{C.GRAY}[RAW] {raw}{C.RESET}")
            return

        msg_type       = packet.get('type', 'CHAT')
        sender         = packet.get('sender', '?')
        message        = packet.get('message', '')
        timestamp      = packet.get('timestamp', ts())
        classification = packet.get('classification', {})

        log_to_file({'direction': 'in', 'time': timestamp,
                     'sender': sender, 'type': msg_type, 'message': message})

        if msg_type == 'SOS':
            self._print(self._fmt_sos(sender, message, timestamp))
        elif msg_type in ('JOIN', 'LEAVE', 'RENAME'):
            self._print(f"{C.GRAY}[{timestamp}] {message}{C.RESET}")
        elif msg_type == 'SYSTEM':
            self._print(f"\n{C.CYAN}{message}{C.RESET}\n{'─'*54}")
            if 'offline_delivered' in packet:
                self._print(
                    f"{C.BG_GREEN}{C.WHITE}  Server confirmed {packet['offline_delivered']} offline message(s) delivered.  {C.RESET}"
                )
        elif msg_type in ('INFO', 'HELP', 'STATUS'):
            self._print(f"\n{C.CYAN}{message}{C.RESET}")
        elif msg_type == 'ERROR':
            self._print(f"{C.RED}ERROR: {message}{C.RESET}")
        elif msg_type == 'BROADCAST':
            self._print(
                f"\n{C.YELLOW}{'='*54}\n  BROADCAST: {message}\n{'='*54}{C.RESET}"
            )
        elif msg_type in ('CHAT', 'LOCATION'):
            self._print(self._fmt_chat(sender, message, timestamp, classification,
                                        offline=packet.get('offline', False)))

    def _fmt_sos(self, sender, message, timestamp):
        sys.stdout.write('\a\a')
        return (
            f"\n{C.BG_RED}{C.WHITE}{C.BOLD}"
            f"\n  SOS ALERT"
            f"\n  From   : {sender}"
            f"\n  Time   : {timestamp}"
            f"\n  Message: {message}"
            f"\n{C.RESET}"
        )

    def _fmt_chat(self, sender, message, timestamp, clf, offline=False):
        category   = clf.get('category', 'GENERAL')
        label      = clf.get('label', 'GENERAL')
        confidence = clf.get('confidence', 0)
        cat_color  = CATEGORY_COLORS.get(category, C.WHITE)
        is_own     = (sender == self.username)
        name_color = C.GREEN + C.BOLD if is_own else C.MAGENTA + C.BOLD
        offline_tag = f" {C.YELLOW}[QUEUED]{C.RESET}" if offline else ""

        line1 = (f"{C.GRAY}[{timestamp}]{C.RESET}{offline_tag} "
                 f"{name_color}{sender}{C.RESET}: {message}")
        line2 = ''
        if category not in ('GENERAL', 'general_chat'):
            line2 = f"  {cat_color}> {label} ({confidence}% confidence){C.RESET}"
        return line1 + ('\n' + line2 if line2 else '')

    # ── Send loop ─────────────────────────────────────────────────────────────

    def _send_loop(self):
        self._print(f"{C.GRAY}Type a message and press Enter. /help for commands.{C.RESET}\n")

        while self.running:
            try:
                sys.stdout.write(f"{C.GREEN}you > {C.RESET}")
                sys.stdout.flush()
                msg = input('')

                if not msg.strip():
                    continue

                # ── Built-in client commands ──────────────────────────────────
                if msg.lower() == '/quit':
                    if self.connected:
                        self._raw_send(json.dumps({'message': msg, 'type': 'CHAT'}) + '\n')
                    break

                if msg.lower() == '/pending':
                    count = len(self.offline_queue)
                    if count:
                        self._print(f"{C.YELLOW}{count} message(s) queued offline:{C.RESET}")
                        for i, pkt in enumerate(self.offline_queue.peek(), 1):
                            self._print(f"  {i}. [{pkt.get('queued_at','')}] {pkt.get('message','')}")
                    else:
                        self._print(f"{C.GREEN}No pending messages.{C.RESET}")
                    continue

                if msg.lower() == '/resend':
                    if self.connected:
                        self._flush_offline_queue()
                    else:
                        self._print(f"{C.RED}Not connected. Queue will auto-flush on reconnect.{C.RESET}")
                    continue

                if msg.startswith('/name '):
                    parts = msg.split(' ', 1)
                    if len(parts) > 1:
                        self.username = parts[1].strip()

                self._send_or_queue(msg)

            except (KeyboardInterrupt, EOFError):
                break

        self.running = False
        self._close_socket()

        remaining = len(self.offline_queue)
        if remaining:
            self._print(
                f"\n{C.YELLOW}{remaining} message(s) saved to offline_queue.json — "
                f"will be sent next time you connect.{C.RESET}"
            )
        self._print(f"\n{C.YELLOW}Disconnected. Goodbye.{C.RESET}")

    # ── Send helpers ──────────────────────────────────────────────────────────

    def _make_packet(self, text: str) -> dict:
        msg_type = 'CHAT'
        if text.startswith('/sos'):
            msg_type = 'SOS'
        elif text.startswith('/loc'):
            msg_type = 'LOCATION'
        return {'message': text, 'type': msg_type, 'queued_at': ts()}

    def _send_or_queue(self, text: str):
        packet = self._make_packet(text)
        raw    = json.dumps(packet) + '\n'

        log_to_file({'direction': 'out', 'time': packet['queued_at'],
                     'sender': self.username, 'message': text})

        if self.connected:
            if self._raw_send(raw):
                return
            self._print(f"{C.YELLOW}Send failed. Message queued.{C.RESET}")

        self.offline_queue.push(packet)
        self._print(
            f"{C.YELLOW}[OFFLINE] Message queued ({len(self.offline_queue)} total). "
            f"Will auto-send when server is reachable.{C.RESET}"
        )

        if not self._reconnecting:
            threading.Thread(target=self._reconnect_loop, daemon=True).start()

    def _raw_send(self, raw: str) -> bool:
        try:
            with self._conn_lock:
                if self.socket and self.connected:
                    self.socket.send(raw.encode('utf-8'))
                    return True
        except Exception:
            self._close_socket()
        return False


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print(BANNER)

    host = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_HOST
    port = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_PORT

    if host == DEFAULT_HOST:
        print(f"{C.YELLOW}Tip — connect to another device on your LAN:{C.RESET}")
        print(f"   python client.py <server-ip>")
        print(f"   Example: python client.py 192.168.1.100\n")

    EmergencyClient(host, port).start()
