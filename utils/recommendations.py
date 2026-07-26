def generate_recommendations(analysis, traffic_density):
    """
    Generate urban planning recommendations based on
    road coverage and user-provided traffic density.
    """

    road = analysis["road_percentage"]

    recommendations = []

    # ----------------------------
    # Traffic Level
    # ----------------------------

    if traffic_density < 30:
        traffic_level = "Low"

    elif traffic_density < 70:
        traffic_level = "Moderate"

    else:
        traffic_level = "High"

    recommendations.append(
        f"Current Traffic Density: {traffic_level} ({traffic_density}%)."
    )

    # ----------------------------
    # Low Road Coverage
    # ----------------------------

    if road < 10:

        recommendations.append(
            "Road coverage is low, indicating limited transportation infrastructure."
        )

        if traffic_density >= 70:

            recommendations.append(
                "High traffic demand with low road coverage detected. Consider expanding the road network."
            )

            recommendations.append(
                "Prioritize construction of alternate routes to reduce congestion."
            )

            recommendations.append(
                "Improve accessibility between residential and commercial areas."
            )

        elif traffic_density >= 30:

            recommendations.append(
                "Current road infrastructure may require gradual expansion to support future traffic growth."
            )

            recommendations.append(
                "Monitor traffic trends before implementing large-scale road development."
            )

        else:

            recommendations.append(
                "Current infrastructure appears adequate for the existing traffic demand."
            )

            recommendations.append(
                "Future road expansion can be planned based on urban development."
            )

    # ----------------------------
    # Moderate Road Coverage
    # ----------------------------

    elif road < 30:

        recommendations.append(
            "Road coverage is moderate and provides balanced connectivity."
        )

        if traffic_density >= 70:

            recommendations.append(
                "Heavy traffic is observed despite adequate road coverage."
            )

            recommendations.append(
                "Implement intelligent traffic management systems and optimize traffic signals."
            )

            recommendations.append(
                "Identify congestion-prone intersections for improvement."
            )

        elif traffic_density >= 30:

            recommendations.append(
                "Maintain the existing road infrastructure through regular maintenance."
            )

            recommendations.append(
                "Monitor traffic growth to determine future infrastructure requirements."
            )

        else:

            recommendations.append(
                "Current road infrastructure sufficiently supports the traffic demand."
            )

            recommendations.append(
                "Focus on preventive maintenance rather than expansion."
            )

    # ----------------------------
    # High Road Coverage
    # ----------------------------

    else:

        recommendations.append(
            "High road coverage indicates a well-developed transportation network."
        )

        if traffic_density >= 70:

            recommendations.append(
                "High traffic demand may lead to congestion despite extensive road infrastructure."
            )

            recommendations.append(
                "Introduce smart traffic monitoring and congestion management strategies."
            )

            recommendations.append(
                "Evaluate public transportation and alternate mobility options."
            )

        elif traffic_density >= 30:

            recommendations.append(
                "Maintain existing infrastructure and improve road safety measures."
            )

            recommendations.append(
                "Continue monitoring traffic trends for future planning."
            )

        else:

            recommendations.append(
                "Road infrastructure exceeds the current traffic demand."
            )

            recommendations.append(
                "Focus on maintenance and efficient utilization of existing roads."
            )

    return recommendations