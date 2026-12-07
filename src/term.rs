//! Minimal POSIX terminal helpers: window size, RAII cbreak mode, and non-blocking key reads.

use std::io::{self, Write};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Quit,
    Theme,
    Compact,
    Layout,
}

/// Query terminal `(columns, rows)` via `ioctl(TIOCGWINSZ)`, defaulting to `(80, 24)`.
pub fn terminal_size() -> (usize, usize) {
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (80, 24)
}

pub fn stdin_is_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) == 1 }
}

/// RAII guard that puts stdin in cbreak mode (no echo, immediate single-byte reads)
/// and hides the cursor, restoring both unconditionally on drop.
pub struct TerminalGuard {
    orig: Option<libc::termios>,
    hide_cursor: bool,
}

impl TerminalGuard {
    pub fn enter(no_color: bool) -> Self {
        let orig = if stdin_is_tty() {
            unsafe {
                let mut t: libc::termios = std::mem::zeroed();
                if libc::tcgetattr(libc::STDIN_FILENO, &mut t) == 0 {
                    let saved = t;
                    t.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
                    t.c_cc[libc::VMIN] = 1;
                    t.c_cc[libc::VTIME] = 0;
                    if libc::tcsetattr(libc::STDIN_FILENO, libc::TCSADRAIN, &t) == 0 {
                        Some(saved)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        } else {
            None
        };

        let hide_cursor = !no_color;
        if hide_cursor {
            let mut out = io::stdout().lock();
            let _ = out.write_all(b"\x1b[?25l");
            let _ = out.flush();
        }

        Self { orig, hide_cursor }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if let Some(ref saved) = self.orig {
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSADRAIN, saved);
            }
        }
        if self.hide_cursor {
            let mut out = io::stdout().lock();
            let _ = out.write_all(b"\x1b[?25h");
            let _ = out.flush();
        }
    }
}

fn poll_readable(fd: libc::c_int, timeout_ms: libc::c_int) -> bool {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    unsafe { libc::poll(&mut pfd, 1, timeout_ms) > 0 && (pfd.revents & libc::POLLIN) != 0 }
}

/// Wait up to `timeout` for a single keypress; returns `None` on timeout or ignored keys.
pub fn wait_for_key(timeout: Duration) -> Option<Key> {
    if !stdin_is_tty() {
        std::thread::sleep(timeout);
        return None;
    }

    let ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
    if !poll_readable(libc::STDIN_FILENO, ms) {
        return None;
    }

    let mut byte = [0u8; 1];
    let n = unsafe { libc::read(libc::STDIN_FILENO, byte.as_mut_ptr() as *mut libc::c_void, 1) };
    if n <= 0 {
        return None;
    }

    match byte[0] {
        b'q' | b'Q' | 0x03 => Some(Key::Quit),
        0x1b => {
            // Standalone Esc quits; multi-byte escape sequences (arrows) are drained and ignored
            if poll_readable(libc::STDIN_FILENO, 20) {
                let mut drain = [0u8; 8];
                unsafe {
                    libc::read(
                        libc::STDIN_FILENO,
                        drain.as_mut_ptr() as *mut libc::c_void,
                        drain.len(),
                    );
                }
                None
            } else {
                Some(Key::Quit)
            }
        }
        b't' | b'T' => Some(Key::Theme),
        b'c' | b'C' => Some(Key::Compact),
        b'l' | b'L' => Some(Key::Layout),
        _ => None,
    }
}
