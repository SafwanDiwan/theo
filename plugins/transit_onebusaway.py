import os
import requests

def transit_onebusaway(stop_id: str = "1_75403") -> dict:
    """Get real-time transit arrival times for a given OneBusAway stop ID (defaults to a Seattle stop).

    Args:
        stop_id: OneBusAway stop ID string (e.g., '1_75403' or agency-prefixed stop ID)

    Returns:
        Dictionary containing upcoming arrivals and status.
    """
    api_key = os.getenv("ONEBUSAWAY_API_KEY", "TEST")
    url = f"https://api.pugetsound.onebusaway.org/api/where/arrivals-and-departures-for-stop/{stop_id}.json?key={api_key}"
    
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        if data.get("code") == 200:
            arrivals = data.get("data", {}).get("entry", {}),get("arrivalsAndDepartures", [])
            summary = []
            for arr in arrivals[:5]:
                route = arr.get("routeShortName") or arr.get("tripId")
                headsign = arr.get("tripHeadsign")
                # Predicted arrival or scheduled arrival
                time_epoch = arr.get("predictedArrivalTime") or arr.get("scheduledArrivalTime")
                summary.append({"route": route, "headsign": headsign, "epoch_time": time_epoch})
            return {"stop_id": stop_id, "upcoming_arrivals": summary}
        return {"error": "Failed to fetch transit data", "details": data}
    except Exception as e:
        return {"error": str(e)}
