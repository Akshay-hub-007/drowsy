from langchain.tools import tool
from geopy.geocoders import Nominatim



import geocoder
from geopy.geocoders import Nominatim

def get_location():
    """Get the current location """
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
