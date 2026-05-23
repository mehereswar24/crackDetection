def classify_severity(metrics):
    """
    Severity based ONLY on risk score
    """

    risk = metrics.get("risk_score", 0)

    if risk < 45:
        return "LOW"

    elif risk < 65:
        return "MEDIUM"

    else:
        return "HIGH"