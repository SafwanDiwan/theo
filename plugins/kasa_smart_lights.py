import asyncio
import json
import struct

async def _send_kasa_command(ip: str, command: dict, port: int = 9999, timeout: float = 3.0) -> dict:
    """Send an encrypted command to a Kasa smart device over TCP port 9999."""
    json_str = json.dumps(command)
    # Kasa encryption: XOR cipher with initial key 171
    key = 171
    encrypted = bytearray()
    for char in json_str:
        a = key ^ ord(char)
        key = a
        encrypted.append(a)
    
    # Prefix with 4-byte big-endian length
    payload = struct.pack(">I", len(json_str)) + bytes(encrypted)
    
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(ip, port), timeout=timeout
    )
    writer.write(payload)
    await writer.drain()
    
    # Read response length
    length_bytes = await asyncio.wait_for(reader.readexactly(4), timeout=timeout)
    length = struct.unpack(">I", length_bytes)[0]
    
    # Read response body
    enc_response = await asyncio.wait_for(reader.readexactly(length), timeout=timeout)
    writer.close()
    await writer.wait_closed()
    
    # Decrypt response
    key = 171
    decrypted_chars = []
    for b in enc_response:
        plain = key ^ b
        key = b
        decrypted_chars.append(chr(plain))
        
    return json.loads("".join(decrypted_chars))

def control_kasa_light(ip: str, state: str) -> str:
    """
    Control a Kasa smart light or plug at the given IP address.

    Args:
        ip: The local IP address of the Kasa device (e.g., '192.168.1.50').
        state: Desired state, either 'on' or 'off'.

    Returns:
        A status message confirming the action or describing an error.
    """
    state_bool = state.lower() == 'on'
    command = {
        "system": {
            "set_relay_state": {"state": 1 if state_bool else 0}
        }
    }
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        response = loop.run_until_complete(_send_kasa_command(ip, command))
        loop.close()
        
        err_code = response.get("system", {}).get("set_relay_state", {}).get("err_code", -1)
        if err_code == 0:
            return f"Successfully turned {state} Kasa device at {ip}."
        else:
            return f"Device at {ip} returned error code: {err_code}"
    except Exception as e:
        return f"Failed to communicate with Kasa device at {ip}: {str(e)}"
