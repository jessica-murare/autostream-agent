def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Mock API function to capture a lead.
    In production, this would POST to a CRM like HubSpot or Salesforce.
    """
    print(f"\n✅ Lead captured successfully!")
    print(f"   Name     : {name}")
    print(f"   Email    : {email}")
    print(f"   Platform : {platform}")
    return {
        "status": "success",
        "message": f"Lead captured for {name} ({email}) from {platform}."
    }