"""
🌐 REAL-TIME EMERGENCY DASHBOARD
Shows live data from server.py with auto-updating stats
"""

import socket
import json
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import threading

# Try importing live state from server.py
try:
    from server import SERVER_STATE as DASHBOARD_STATE
    print("✅ Connected to live SERVER_STATE")
except ImportError:
    # fallback demo state
    print("⚠️ SERVER_STATE not found, using demo data")
    DASHBOARD_STATE = {
        'online': 3,
        'messages': [
            {'time': '14:32:01', 'user': 'Rahul', 'message': 'SOS - trapped in building sector 3', 'category': 'SOS', 'priority': 'critical'},
            {'time': '14:31:45', 'user': 'Priya', 'message': 'I am at coordinates 28.7041 77.1025', 'category': 'LOCATION', 'priority': 'high'},
            {'time': '14:30:12', 'user': 'Amit', 'message': 'Need medical supplies at tent B', 'category': 'RESOURCE', 'priority': 'high'},
            {'time': '14:29:00', 'user': 'Nisha', 'message': 'All safe here, 15 survivors', 'category': 'STATUS', 'priority': 'medium'},
        ],
        'sos_alerts': [
            {'time': '14:32:01', 'user': 'Rahul', 'message': 'SOS - trapped in building sector 3', 'ip': '192.168.1.5', 'category': 'SOS'},
        ],
        'users': [
            {'name': 'Rahul', 'ip': '192.168.1.5', 'message_count': 4},
            {'name': 'Priya', 'ip': '192.168.1.7', 'message_count': 2},
            {'name': 'Amit', 'ip': '192.168.1.9', 'message_count': 1},
        ],
        'server_ip': '127.0.0.1',
        'uptime_start': datetime.now().isoformat()
    }

DASHBOARD_PORT = 8080

# Use your existing HTML_PAGE here
HTML_PAGE = '''...'''  # Insert your full HTML_PAGE string here

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # suppress logs

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))

        elif parsed.path == '/api/state':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            # always serve the live DASHBOARD_STATE
            self.wfile.write(json.dumps(DASHBOARD_STATE).encode('utf-8'))

        else:
            self.send_response(404)
            self.end_headers()

def run_dashboard():
    server = HTTPServer(('0.0.0.0', DASHBOARD_PORT), DashboardHandler)
    ip = get_local_ip()
    print(f"🌐 Dashboard running at: http://{ip}:{DASHBOARD_PORT}")
    server.serve_forever()

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '127.0.0.1'

if __name__ == '__main__':
    run_dashboard()
