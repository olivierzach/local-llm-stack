#!/usr/bin/env python3
"""Loopback-only HTTP bridge to the mini worker's reverse SSH Unix socket."""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import select
import socket
import threading


class UnixConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass  # Never log prompts, credentials, or request query strings.

    def relay(self):
        allowed = {'GET': {'/health', '/v1/models'},
                   'POST': {'/tokenize', '/v1/tokenize', '/v1/chat/completions'}}
        if self.path not in allowed.get(self.command, set()):
            self.send_error(404)
            return
        if self.headers.get('Origin') or any(k.lower().startswith('sec-fetch-') for k in self.headers):
            self.send_error(403)
            return
        if self.path in {'/v1/models', '/v1/chat/completions'}:
            supplied = self.headers.get('Authorization', '').encode()
            if not hmac.compare_digest(supplied, self.server.authorization):
                self.send_error(401)
                return
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) > 1:
            self.send_error(400)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 <= length <= 16 * 1024 * 1024:
                raise ValueError()
        except ValueError:
            self.send_error(413)
            return
        self.connection.settimeout(30)
        body = self.rfile.read(length)
        if len(body) != length:
            self.close_connection = True
            return
        upstream = UnixConnection(self.server.socket_path, timeout=3600)
        stopped = threading.Event()
        monitor = None
        started = False
        try:
            upstream.request(self.command, self.path, body=body, headers={
                'Host': '127.0.0.1:8765', 'Content-Type': 'application/json',
                'Accept': self.headers.get('Accept', '*/*'), 'Accept-Encoding': 'identity',
                'Connection': 'close',
            })
            upstream_socket = upstream.sock

            def cancel_on_disconnect():
                while not stopped.wait(0.25):
                    try:
                        readable, _, _ = select.select([self.connection], [], [], 0)
                        if readable and not self.connection.recv(1, socket.MSG_PEEK):
                            upstream_socket.shutdown(socket.SHUT_RDWR)
                            return
                    except OSError:
                        return

            monitor = threading.Thread(target=cancel_on_disconnect, daemon=True)
            monitor.start()
            response = upstream.getresponse()
            self.send_response(response.status)
            self.send_header('Content-Type', response.getheader('Content-Type', 'application/json'))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            started = True
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            if not started:
                self.send_error(503, 'Mini worker transport unavailable')
        finally:
            self.close_connection = True
            stopped.set()
            upstream.close()
            if monitor is not None:
                monitor.join(timeout=1)

    do_GET = relay
    do_POST = relay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    if len(key) < 32 or not all(33 <= ord(c) <= 126 for c in key):
        raise ValueError('a private transport key of at least 32 characters is required')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    server.socket_path = args.socket
    server.authorization = ('Bearer ' + key).encode()
    server.serve_forever()


if __name__ == '__main__':
    main()
