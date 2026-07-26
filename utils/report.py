import os
from datetime import datetime


def generate_report(image_path, analysis, traffic_density, recommendations):
    """
    Generate a road infrastructure analysis report.
    """

    os.makedirs("outputs/reports", exist_ok=True)

    report_path = "outputs/reports/analysis_report.txt"

    # Determine Traffic Level
    if traffic_density < 30:
        traffic_level = "Low"
    elif traffic_density < 70:
        traffic_level = "Moderate"
    else:
        traffic_level = "High"

    with open(report_path, "w") as report:

        report.write("SMART URBAN PLANNING ANALYSIS REPORT\n")
        report.write("=" * 50 + "\n\n")

        report.write(f"Generated On : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}\n")  # noqa: DTZ005
        report.write(f"Image        : {os.path.basename(image_path)}\n\n")

        report.write("IMAGE ANALYSIS\n")
        report.write("-" * 50 + "\n")

        report.write(f"Road Coverage        : {analysis['road_percentage']}%\n")
        report.write(f"Background Coverage  : {analysis['background_percentage']}%\n")
        report.write(f"Traffic Density      : {traffic_density}% ({traffic_level})\n\n")

        report.write("URBAN PLANNING RECOMMENDATIONS\n")
        report.write("-" * 50 + "\n")

        report.writelines(f"{i}. {recommendation}\n" for i, recommendation in enumerate(recommendations, start=1))

        report.write("\n")
        report.write("=" * 50 + "\n")
        report.write("End of Report\n")

    return report_path