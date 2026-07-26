import numpy as np


def calculate_road_percentage(mask):
    """
    Calculate percentage of road pixels.
    """

    road_pixels = np.sum(mask == 1)
    total_pixels = mask.size

    road_percentage = (road_pixels / total_pixels) * 100

    return round(road_percentage, 2)


def calculate_background_percentage(mask):
    """
    Calculate percentage of background pixels.
    """

    road_percentage = calculate_road_percentage(mask)

    return round(100 - road_percentage, 2)


def analyze_mask(mask):
    """
    Return all analysis results.
    """

    analysis = {
        "road_percentage": calculate_road_percentage(mask),
        "background_percentage": calculate_background_percentage(mask),
    }

    return analysis
