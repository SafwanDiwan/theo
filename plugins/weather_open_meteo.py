import os
import urllib.request
import json

def weather_open_meteo(latitude: float = 44.9778, longitude: float = -93.2650, timezone: str = "auto") -> dict:
    """Get current weather and forecast for a given location using Open-Meteo (defaults to Minneapolis, MN).
    
    Args:
        latitude: Latitude coordinate (default Minneapolis ~44.9778)
        longitude: Longitude coordinate (default Minneapolis ~-93.2650)
        timezone: Timezone string or 'auto'
        
    Returns:
        Dictionary containing temperature, wind speed, and weather condition description.
    """
    url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m&timezone={timezone}"
    
    req = urllib.request.Request(url, headers={"User-Agent": "TheoAssistant/1.0"})
    with urllib.request.urlopen(req, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))
        
    current = data.get("current", {})
    temp = current.get("temperature_2m")
    apparent = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")
    code = current.get("weather_code")
    
    # Simple WMO weather interpretation
    weather_descriptions = {
        0: "Clear sky",
        1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 62: "Moderate rain", 63: "Heavy rain",
        71: "Slight snow fall", 73: "Moderate snow fall", 75: "Heavy snow fall",
        95: "Thunderstorm"
    }
    condition = weather_descriptions.get(code, f"Code {code}")
    
    return {
        "temperature_celsius": temp,
        "feels_like_celsius": apparent,
        "humidity_percent": humidity,
        "wind_speed_kmh": wind,
        "condition": condition,
        "units": data.get("current_units", {})
    }
