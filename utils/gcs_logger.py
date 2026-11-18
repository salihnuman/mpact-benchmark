import os
import json

try:
    import gspread
    from google.oauth2.service_account import Credentials
except ImportError:
    gspread = None

def append_to_sheet(sheet_name, method_name, mAP, label_prec, label_rec, label_f1, overall_prec, overall_rec, overall_f1):
    """
    Appends training results to the Google Sheet.
    """
    if gspread is None:
        print("Warning: gspread or google-auth is not installed. Skipping Google Sheets logging.")
        return

    # Path to the service account JSON key file
    cred_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "credentials.json")
    
    if not os.path.exists(cred_path):
        print(f"Warning: Google Sheets credentials not found at {cred_path}. Skipping logging.")
        return
        
    try:
        # Define the scope
        scopes = [
            'https://www.googleapis.com/auth/spreadsheets',
            'https://www.googleapis.com/auth/drive'
        ]
        
        # Authenticate using the service account
        credentials = Credentials.from_service_account_file(cred_path, scopes=scopes)
        client = gspread.authorize(credentials)
        
        # Open the sheet by its ID
        # Optional: set MPACT_SHEET_ID to log results to your own Google Sheet.
        sheet_id = os.environ.get("MPACT_SHEET_ID", "")
        if not sheet_id:
            return
        spreadsheet = client.open_by_key(sheet_id)
        
        try:
            sheet = spreadsheet.worksheet(sheet_name)
        except gspread.exceptions.WorksheetNotFound:
            sheet = spreadsheet.add_worksheet(title=sheet_name, rows="100", cols="20")
        
        # Check if headers exist (if sheet is empty), if not write them
        if not sheet.get_all_values():
            headers = ["Method", "mAP", "Label Precision", "Label Recall", "Label F1", 
                       "Overall Precision", "Overall Recall", "Overall F1"]
            sheet.append_row(headers)
            
        # Format metrics to 4 decimal places
        row = [
            method_name,
            f"{mAP:.4f}",
            f"{label_prec:.4f}",
            f"{label_rec:.4f}",
            f"{label_f1:.4f}",
            f"{overall_prec:.4f}",
            f"{overall_rec:.4f}",
            f"{overall_f1:.4f}"
        ]
        
        sheet.append_row(row)
        print(f"==> Successfully logged results for {method_name} to Google Sheets!")
        
    except Exception as e:
        import traceback
        print(f"Error logging to Google Sheets:")
        traceback.print_exc()
