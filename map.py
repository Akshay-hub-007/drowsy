import requests
import geocoder
from geopy.geocoders import Nominatim
from geopy.distance import geodesic

def get_location():
    """Get the current location using IP"""
    g = geocoder.ip('me')
    if g.ok and g.latlng:
        lat, lon = g.latlng
        
        geolocator = Nominatim(user_agent="GetLoc")
        location = geolocator.reverse(f"{lat}, {lon}", language="en")
        
        return {
            "latitude": lat,
            "longitude": lon,
            "city": g.city,
            "country": g.country,
            "address": location.address if location else None
        }
    
    return {
        "latitude": None,
        "longitude": None,
        "city": None,
        "country": None,
        "address": None
    }

def find_nearby(search_type="hotels", radius=2000):
    """Find nearby places using OpenStreetMap (Overpass API)"""
    loc = get_location()
    if not loc["latitude"]:
        print("Could not detect location.")
        return
    
    user_location = (loc["latitude"], loc["longitude"])

    # Use Photon API for place search
    url = "https://photon.komoot.io/api/"
    params = {
        "q": search_type,
        "lat": user_location[0],
        "lon": user_location[1]
    }
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Error fetching data from Photon API: {e}")
        return

    results = []
    for feature in data.get('features', []):
        props = feature.get('properties', {})
        geometry = feature.get('geometry', {})
        coords = geometry.get('coordinates', [None, None])
        lon, lat = coords[0], coords[1]
        name = props.get('name', props.get('street', 'Unnamed'))
        address = props.get('city', '')
        distance = geodesic(user_location, (lat, lon)).km if lat and lon else None

        results.append({
            "name": name,
            "address": address,
            "latitude": lat,
            "longitude": lon,
            "distance_km": distance
        })

    # Sort by distance
    results = [r for r in results if r["distance_km"] is not None]
    results = sorted(results, key=lambda x: x["distance_km"])

    print(f"\nYour Location: {loc['address']}")
    print(f"\nNearest {search_type}s (Photon API):")

    for place in results[:5]:  # top 5 nearest
        print(f"{place['name']} - {place['address']} "
              f"({place['distance_km']:.2f} km away)")

# Example: Find nearest gas stations
find_nearby("nearest xerox shop")
