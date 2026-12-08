import pandas as pd
import re

def clean_text(text):
    # Define the replacements
    replacements = {
        '३': '',
        '१': '',
        '9': '',
        '-': '',
        '[': '',
        '5': '',
        '५': '',
        '६': '',
        '2': '',
        '0': '',
        '२': '',
        '|': '',
        '1': '',
        '७': '',
        '९': '',
        '7': '',
        '4': '',
        '४': '',
        '3': '',
        '/': '',
        '8': '',
        '३': '',
        '८': ''

    }
    
    # Apply the replacements
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text)
    
    return text