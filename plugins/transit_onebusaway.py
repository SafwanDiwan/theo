import os
import requests

def transit_onebusaway(stop_id: str = "1_10910") -> dict:
    """Get real-time transit arrival times for a given OneBusAway stop ID.

    Args:
        stop_id: OneBusAway stop ID string (e.g., '1_10910' for 12th Ave NE & NE 47th St)

    Returns:
        Dictionary containing upcoming arrivals and status.
    """
    api_key = os.getenv("ONEBUSAWAY_API_KEY", "TEST")
    url = f"https://api.pugetsound.onebusaway.org/api/where/arrivals-and-departures-for-stop/{stop_id}.json?key={api_key}"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        if data.get("code") == 200:
            entry = data.get("data", {}).get("entry", {})
            arrivals = entry.get("arrivalsAndDepartures", [])
            results = []
            for arr in arrivals:
                results.append({
                    "route": arr.get("routeShortName"),
                    "trip_headsign": arr.get("tripHeadsign"),
                    "predicted_departure_time": arr.get("predictedDepartureTime"),
                    "scheduled_departure_time": arr.get("scheduledDepartureTime"),
                })
            return {"stop_id": stop_id, "arrivals": results}
        else:
            return {"error": f"API returned code {data.get('code')}", "details": data}
    except Exception as e:
        return {"error": str(e)}
