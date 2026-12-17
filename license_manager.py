"""
BG Remover - License & Subscription Manager (Polar.sh Edition)
Provides hardware-locked activation, DPAPI + HMAC-SHA256 encrypted local leases,
Polar License Key API integration (pinned to 2026-10), clock-rollback checks,
and a capped 14-day (+3 day transient) offline grace period.
"""

import os
import json
import base64
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import platform
import subprocess
import time
import urllib.request
import urllib.parse
import urllib.error
import uuid

POLAR_API_BASE = "https://api.polar.sh/v1"
POLAR_API_VERSION = "2026-10"
# Polar Organization ID for BG Remover (hardcoded to prevent env-var spoofing)
POLAR_ORGANIZATION_ID = "a91c3bef-5e92-4ef8-9d6f-b5c3451150a9"
OFFLINE_GRACE_PERIOD_DAYS = 14
MAX_OFFLINE_EXTENSION_DAYS = 3
CLOCK_ROLLBACK_TOLERANCE_SEC = 3600
_LEASE_HMAC_SALT = "|BGRemover-v6-Lease-HMAC"


def _polar_headers() -> dict[str, str]:
    """Return standard headers for Polar API requests pinned to POLAR_API_VERSION."""
    return {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Polar-Version": POLAR_API_VERSION,
        "User-Agent": "BGRemover/6.0 (Windows)"
    }


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


def _dpapi_protect(raw: bytes, entropy: bytes) -> bytes:
    """Encrypt bytes using Windows DPAPI (CryptProtectData) bound to current user."""
    if platform.system() != "Windows":
        return raw
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(raw, len(raw))
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
    ent_blob = _DATA_BLOB(len(entropy), ctypes.cast(ent_buf, ctypes.POINTER(ctypes.c_byte)))
    out_blob = _DATA_BLOB()
    # CRYPTPROTECT_UI_FORBIDDEN = 0x1
    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    ):
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(enc: bytes, entropy: bytes) -> bytes:
    """Decrypt bytes using Windows DPAPI (CryptUnprotectData)."""
    if platform.system() != "Windows":
        return enc
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(enc, len(enc))
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    in_blob = _DATA_BLOB(len(enc), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
    ent_blob = _DATA_BLOB(len(entropy), ctypes.cast(ent_buf, ctypes.POINTER(ctypes.c_byte)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    ):
        raise OSError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def compute_hardware_id() -> str:
    """Computes a unique SHA-256 machine hash based on BIOS UUID, MachineGuid, and CPU."""
    elements = [platform.node(), platform.processor(), platform.machine()]

    if platform.system() == "Windows":
        # 1. Try Windows MachineGuid from Registry
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                guid, _ = winreg.QueryValueEx(key, "MachineGuid")
                if guid:
                    elements.append(str(guid))
        except Exception:
            pass

        # 2. Try BIOS Serial Number via PowerShell
        try:
            cmd = 'powershell -NoProfile -Command "(Get-CimInstance Win32_BIOS).SerialNumber"'
            serial = subprocess.check_output(cmd, shell=True, timeout=3).decode().strip()
            if serial and serial.lower() not in ["to be filled by o.e.m.", "default string", "none", "0"]:
                elements.append(serial)
        except Exception:
            pass

    # Fallback to MAC address
    elements.append(str(uuid.getnode()))

    raw_combined = "|".join(elements)
    return hashlib.sha256(raw_combined.encode("utf-8")).hexdigest()


def get_lease_filepath() -> str:
    """Returns the path to the encrypted license lease file."""
    user_data = os.path.join(os.getenv("LOCALAPPDATA", ""), "BG Remover")
    os.makedirs(user_data, exist_ok=True)
    return os.path.join(user_data, "license.dat")


class LicenseManager:
    def __init__(self):
        self.hwid = compute_hardware_id()
        self.lease_path = get_lease_filepath()
        self._hmac_key = hashlib.sha256((self.hwid + _LEASE_HMAC_SALT).encode("utf-8")).digest()

    def activate_online(self, license_key: str) -> tuple[bool, str]:
        """Activates a license key with Polar.sh."""
        key = (license_key or "").strip()
        if not key:
            return False, "Please enter a valid license key."

        payload = json.dumps({
            "key": key,
            "organization_id": POLAR_ORGANIZATION_ID,
            "label": f"PC ({self.hwid[:8]})"
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{POLAR_API_BASE}/customer-portal/license-keys/activate",
            data=payload,
            headers=_polar_headers()
        )

        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                result = json.loads(response.read().decode("utf-8"))
                activation_id = result.get("id", "")
                lic_data = result.get("license_key", {})
                cust_email = lic_data.get("user_id", "")

                lease = {
                    "key": key,
                    "instance_id": activation_id,
                    "customer_email": cust_email,
                    "last_verified": time.time(),
                    "hwid": self.hwid,
                    "status": "active"
                }
                self._write_lease(lease)
                return True, "License activated successfully! Pro features unlocked."

        except urllib.error.HTTPError as err:
            try:
                body = json.loads(err.read().decode("utf-8"))
                detail = body.get("detail", body.get("error", f"HTTP Error {err.code}"))
                if isinstance(detail, list) and len(detail) > 0:
                    detail = detail[0].get("msg", str(detail))
                return False, f"Activation error: {detail}"
            except Exception:
                return False, f"Server responded with error code {err.code}."
        except Exception as err:
            return False, f"Could not connect to activation server: {err}"

    def is_license_valid(self) -> tuple[bool, str]:
        """Validates the local lease with clock-rollback checks and a 14-day offline grace period."""
        if not os.path.exists(self.lease_path):
            return False, "Unlicensed (Community Edition)"

        try:
            lease = self._read_lease()
            if not lease:
                return False, "Unlicensed"

            # Verify machine hardware binding
            if lease.get("hwid") != self.hwid:
                return False, "License file belongs to another computer."

            if lease.get("status") != "active":
                return False, "License is inactive."

            now = time.time()
            last_verified = float(lease.get("last_verified", 0))
            # Clock-rollback protection: if system clock moved backward > 1 hour, force online check
            if last_verified <= 0 or now < (last_verified - CLOCK_ROLLBACK_TOLERANCE_SEC):
                return self.verify_online()

            elapsed_days = (now - last_verified) / (24 * 3600)
            if elapsed_days < OFFLINE_GRACE_PERIOD_DAYS:
                days_left = max(0, int(OFFLINE_GRACE_PERIOD_DAYS - elapsed_days))
                return True, f"Pro Active (Offline grace: {days_left} days remaining)"

            # Grace period elapsed -> revalidate online silently
            return self.verify_online()
        except Exception:
            return False, "Corrupted license data."

    def verify_online(self) -> tuple[bool, str]:
        """Pings Polar.sh to verify that subscription is still active."""
        lease = self._read_lease()
        if not lease:
            return False, "No active license."

        payload = json.dumps({
            "key": lease.get("key", ""),
            "organization_id": POLAR_ORGANIZATION_ID,
            "activation_id": lease.get("instance_id", "")
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{POLAR_API_BASE}/customer-portal/license-keys/validate",
            data=payload,
            headers=_polar_headers()
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                lic_data = res.get("license_key", {})
                status = lic_data.get("status", "granted")
                if status == "granted":
                    lease["last_verified"] = time.time()
                    self._write_lease(lease)
                    return True, "Pro Active (Subscription Verified)"

                # License expired or revoked
                lease["status"] = "expired"
                self._write_lease(lease)
                return False, "Subscription has expired or been cancelled."
        except urllib.error.HTTPError as err:
            if err.code in (400, 403, 404):
                lease["status"] = "expired"
                self._write_lease(lease)
                return False, "Subscription has expired or is no longer valid."
            return self._offline_extension_check(lease)
        except Exception:
            return self._offline_extension_check(lease)

    def _offline_extension_check(self, lease: dict) -> tuple[bool, str]:
        """Allows a short capped offline extension on transient network errors, never infinite."""
        now = time.time()
        last_verified = float(lease.get("last_verified", 0))
        if last_verified <= 0 or now < (last_verified - CLOCK_ROLLBACK_TOLERANCE_SEC):
            return False, "Unable to verify license online (clock or network error)."
        elapsed_days = (now - last_verified) / (24 * 3600)
        if elapsed_days < (OFFLINE_GRACE_PERIOD_DAYS + MAX_OFFLINE_EXTENSION_DAYS):
            return True, "Pro Active (Temporary Offline Mode)"
        return False, "Offline grace period expired. Please connect to the internet to verify your subscription."

    def deactivate_license(self) -> tuple[bool, str]:
        """Deactivates license key on Polar.sh so it can be used on another PC."""
        lease = self._read_lease()
        if not lease:
            return True, "No license was active."

        key = lease.get("key", "")
        instance_id = lease.get("instance_id", "")

        payload = json.dumps({
            "key": key,
            "organization_id": POLAR_ORGANIZATION_ID,
            "activation_id": instance_id
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{POLAR_API_BASE}/customer-portal/license-keys/deactivate",
            data=payload,
            headers=_polar_headers()
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                pass
        except Exception:
            pass

        if os.path.exists(self.lease_path):
            os.remove(self.lease_path)

        return True, "License deactivated successfully."

    def get_license_info(self) -> dict:
        """Returns details of the active license."""
        lease = self._read_lease()
        if not lease:
            return {}
        return {
            "key": lease.get("key", "")[:8] + "..." + lease.get("key", "")[-4:] if lease.get("key") else "None",
            "email": lease.get("customer_email", "N/A"),
            "status": lease.get("status", "inactive"),
            "hwid": self.hwid[:12]
        }

    def _write_lease(self, data: dict):
        raw = json.dumps(data, sort_keys=True).encode("utf-8")
        sig = hmac.new(self._hmac_key, raw, hashlib.sha256).hexdigest()
        envelope = json.dumps({
            "p": base64.b64encode(raw).decode("ascii"),
            "s": sig,
        }).encode("utf-8")
        protected = _dpapi_protect(envelope, self._hmac_key)
        with open(self.lease_path, "wb") as f:
            f.write(base64.b64encode(protected))

    def _read_lease(self) -> dict:
        if not os.path.exists(self.lease_path):
            return {}
        try:
            with open(self.lease_path, "rb") as f:
                raw_b64 = f.read().strip()
            protected = base64.b64decode(raw_b64)
            envelope_bytes = _dpapi_unprotect(protected, self._hmac_key)
            envelope = json.loads(envelope_bytes.decode("utf-8"))
            raw = base64.b64decode(envelope["p"])
            expected_sig = hmac.new(self._hmac_key, raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(envelope.get("s", ""), expected_sig):
                return {}
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}
