"""
Privacy compliance audit tool.

Validates that detection event logs comply with privacy-by-design principles:
- No raw video frames stored
- No facial features extracted
- Only bounding box coordinates and metadata
- DetectionEvent schema compliance

Usage:
    python -m src.utils.privacy_audit --log-dir logs/
    python -m src.utils.privacy_audit --log-path logs/detections.json --report audit_report.txt
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import re


class PrivacyAudit:
    """Privacy compliance auditor for detection logs."""
    
    def __init__(self):
        self.violations: List[Dict] = []
        self.warnings: List[Dict] = []
        self.checks_passed = 0
        self.checks_failed = 0
        
    def audit_log_file(self, log_path: Path) -> bool:
        """
        Audit a single log file for privacy compliance.
        
        Returns:
            True if all checks pass, False if violations found
        """
        print(f"\n{'='*80}")
        print(f"Auditing: {log_path}")
        print('='*80)
        
        if not log_path.exists():
            self._record_violation("file_not_found", f"Log file not found: {log_path}")
            return False
        
        # Read log file
        try:
            with open(log_path, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            self._record_violation("file_read_error", f"Failed to read log file: {e}")
            return False
        
        print(f"Total events: {len(lines)}")
        
        # Audit each event
        all_passed = True
        for line_num, line in enumerate(lines, start=1):
            try:
                event = json.loads(line.strip())
                if not self._audit_event(event, log_path, line_num):
                    all_passed = False
            except json.JSONDecodeError as e:
                self._record_violation(
                    "invalid_json",
                    f"Line {line_num}: Invalid JSON - {e}",
                    log_path
                )
                all_passed = False
        
        return all_passed
    
    def _audit_event(self, event: Dict, log_path: Path, line_num: int) -> bool:
        """Audit a single detection event."""
        passed = True
        
        # Check 1: No raw frame data
        if not self._check_no_raw_frames(event):
            self._record_violation(
                "raw_frame_data",
                f"Line {line_num}: Event contains raw frame data",
                log_path
            )
            passed = False
        else:
            self.checks_passed += 1
        
        # Check 2: No facial features
        if not self._check_no_facial_features(event):
            self._record_violation(
                "facial_features",
                f"Line {line_num}: Event contains facial features",
                log_path
            )
            passed = False
        else:
            self.checks_passed += 1
        
        # Check 3: Only allowed fields (bbox + metadata)
        if not self._check_allowed_fields(event, line_num, log_path):
            passed = False
        else:
            self.checks_passed += 1
        
        # Check 4: Schema compliance
        if not self._check_schema_compliance(event, line_num, log_path):
            passed = False
        else:
            self.checks_passed += 1
        
        # Check 5: No PII in text fields
        if not self._check_no_pii(event, line_num, log_path):
            passed = False
        else:
            self.checks_passed += 1
        
        return passed
    
    def _check_no_raw_frames(self, event: Dict) -> bool:
        """Verify no raw frame data (pixels, base64 images, etc.)."""
        suspicious_keys = [
            "frame", "image", "pixels", "raw_data", "base64",
            "jpg", "jpeg", "png", "bitmap", "cv2_image"
        ]
        
        def check_dict(d: Dict) -> bool:
            for key, value in d.items():
                # Check key names
                if any(sus in key.lower() for sus in suspicious_keys):
                    return False
                
                # Check for large binary data (likely images)
                if isinstance(value, str) and len(value) > 10000:
                    # Could be base64 encoded image
                    return False
                
                # Recursively check nested dicts
                if isinstance(value, dict):
                    if not check_dict(value):
                        return False
            
            return True
        
        return check_dict(event)
    
    def _check_no_facial_features(self, event: Dict) -> bool:
        """Verify no facial features (landmarks, embeddings, etc.)."""
        facial_keys = [
            "face", "facial", "landmark", "nose", "eye", "mouth",
            "chin", "cheek", "forehead", "face_embedding", "face_id"
        ]
        
        def check_dict(d: Dict) -> bool:
            for key in d.keys():
                if any(facial in key.lower() for facial in facial_keys):
                    return False
                
                if isinstance(d[key], dict):
                    if not check_dict(d[key]):
                        return False
            
            return True
        
        return check_dict(event)
    
    def _check_allowed_fields(self, event: Dict, line_num: int, log_path: Path) -> bool:
        """Verify only allowed fields are present."""
        allowed_top_level = {
            "event_id", "timestamp", "camera_id", "person", "object", "track_id"
        }
        
        allowed_person = {
            "bbox", "confidence", "track_id"
        }
        
        allowed_object = {
            "bbox", "classification", "confidence", "is_unusual", "weirdness_score"
        }
        
        # Check top-level fields
        for key in event.keys():
            if key not in allowed_top_level:
                self._record_warning(
                    "unexpected_field",
                    f"Line {line_num}: Unexpected top-level field '{key}'",
                    log_path
                )
        
        # Check person fields
        if "person" in event and isinstance(event["person"], dict):
            for key in event["person"].keys():
                if key not in allowed_person:
                    self._record_warning(
                        "unexpected_field",
                        f"Line {line_num}: Unexpected person field '{key}'",
                        log_path
                    )
        
        # Check object fields
        if "object" in event and isinstance(event["object"], dict):
            for key in event["object"].keys():
                if key not in allowed_object:
                    self._record_warning(
                        "unexpected_field",
                        f"Line {line_num}: Unexpected object field '{key}'",
                        log_path
                    )
        
        return True  # Warnings, not violations
    
    def _check_schema_compliance(self, event: Dict, line_num: int, log_path: Path) -> bool:
        """Verify DetectionEvent schema compliance."""
        passed = True
        
        # Required fields
        required_fields = ["event_id", "timestamp", "camera_id"]
        for field in required_fields:
            if field not in event:
                self._record_violation(
                    "missing_required_field",
                    f"Line {line_num}: Missing required field '{field}'",
                    log_path
                )
                passed = False
        
        # Check bbox format [x, y, w, h]
        if "person" in event and "bbox" in event["person"]:
            bbox = event["person"]["bbox"]
            if not self._is_valid_bbox(bbox):
                self._record_violation(
                    "invalid_bbox",
                    f"Line {line_num}: Invalid person bbox format (expected [x,y,w,h])",
                    log_path
                )
                passed = False
        
        if "object" in event and "bbox" in event["object"]:
            bbox = event["object"]["bbox"]
            if not self._is_valid_bbox(bbox):
                self._record_violation(
                    "invalid_bbox",
                    f"Line {line_num}: Invalid object bbox format (expected [x,y,w,h])",
                    log_path
                )
                passed = False
        
        # Check confidence scores [0, 1]
        if "person" in event and "confidence" in event["person"]:
            conf = event["person"]["confidence"]
            if not (0.0 <= conf <= 1.0):
                self._record_violation(
                    "invalid_confidence",
                    f"Line {line_num}: Person confidence out of range [0,1]: {conf}",
                    log_path
                )
                passed = False
        
        if "object" in event and "confidence" in event["object"]:
            conf = event["object"]["confidence"]
            if not (0.0 <= conf <= 1.0):
                self._record_violation(
                    "invalid_confidence",
                    f"Line {line_num}: Object confidence out of range [0,1]: {conf}",
                    log_path
                )
                passed = False
        
        # Check weirdness score [0, 1]
        if "object" in event and "weirdness_score" in event["object"]:
            score = event["object"]["weirdness_score"]
            if not (0.0 <= score <= 1.0):
                self._record_violation(
                    "invalid_weirdness",
                    f"Line {line_num}: Weirdness score out of range [0,1]: {score}",
                    log_path
                )
                passed = False
        
        return passed
    
    def _check_no_pii(self, event: Dict, line_num: int, log_path: Path) -> bool:
        """Check for potential PII in text fields."""
        passed = True
        
        # Check camera_id for suspicious patterns
        if "camera_id" in event:
            camera_id = str(event["camera_id"])
            
            # Check for email addresses
            if re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', camera_id):
                self._record_violation(
                    "pii_email",
                    f"Line {line_num}: camera_id contains email address",
                    log_path
                )
                passed = False
            
            # Check for phone numbers (basic pattern)
            if re.search(r'\d{3}[-.]?\d{3}[-.]?\d{4}', camera_id):
                self._record_violation(
                    "pii_phone",
                    f"Line {line_num}: camera_id contains phone number pattern",
                    log_path
                )
                passed = False
        
        return passed
    
    def _is_valid_bbox(self, bbox) -> bool:
        """Validate bounding box format [x, y, w, h]."""
        if not isinstance(bbox, list):
            return False
        if len(bbox) != 4:
            return False
        if not all(isinstance(x, (int, float)) for x in bbox):
            return False
        # Check coordinates are non-negative
        if any(x < 0 for x in bbox):
            return False
        return True
    
    def _record_violation(self, violation_type: str, message: str, log_path: Path = None):
        """Record a privacy violation."""
        self.violations.append({
            "type": violation_type,
            "message": message,
            "file": str(log_path) if log_path else None,
            "timestamp": datetime.now().isoformat()
        })
        self.checks_failed += 1
    
    def _record_warning(self, warning_type: str, message: str, log_path: Path = None):
        """Record a warning (non-critical)."""
        self.warnings.append({
            "type": warning_type,
            "message": message,
            "file": str(log_path) if log_path else None,
            "timestamp": datetime.now().isoformat()
        })
    
    def print_report(self):
        """Print audit report to console."""
        print("\n" + "="*80)
        print("PRIVACY AUDIT REPORT".center(80))
        print("="*80)
        
        print(f"\nChecks passed: {self.checks_passed}")
        print(f"Checks failed: {self.checks_failed}")
        print(f"Warnings: {len(self.warnings)}")
        
        # Violations
        if self.violations:
            print("\n" + "-"*80)
            print(f"❌ VIOLATIONS FOUND ({len(self.violations)})".center(80))
            print("-"*80)
            
            for i, violation in enumerate(self.violations[:20], start=1):  # Show first 20
                print(f"\n{i}. {violation['type'].upper()}")
                print(f"   {violation['message']}")
                if violation['file']:
                    print(f"   File: {violation['file']}")
            
            if len(self.violations) > 20:
                print(f"\n... and {len(self.violations) - 20} more violations")
        
        # Warnings
        if self.warnings:
            print("\n" + "-"*80)
            print(f"⚠️  WARNINGS ({len(self.warnings)})".center(80))
            print("-"*80)
            
            for i, warning in enumerate(self.warnings[:10], start=1):  # Show first 10
                print(f"\n{i}. {warning['type'].upper()}")
                print(f"   {warning['message']}")
            
            if len(self.warnings) > 10:
                print(f"\n... and {len(self.warnings) - 10} more warnings")
        
        # Summary
        print("\n" + "="*80)
        print("COMPLIANCE STATUS".center(80))
        print("="*80)
        
        if len(self.violations) == 0:
            print("\n✅ PASS - All privacy checks passed")
            print("   No raw frames, no facial features, schema compliant")
        else:
            print(f"\n❌ FAIL - {len(self.violations)} privacy violations found")
            print("   Review violations above and fix before deployment")
        
        print("\n" + "="*80 + "\n")
    
    def save_report(self, output_path: Path):
        """Save audit report to file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("PRIVACY AUDIT REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Checks passed: {self.checks_passed}\n")
            f.write(f"Checks failed: {self.checks_failed}\n")
            f.write(f"Warnings: {len(self.warnings)}\n\n")
            
            if self.violations:
                f.write("VIOLATIONS\n")
                f.write("-"*80 + "\n")
                for violation in self.violations:
                    f.write(f"\nType: {violation['type']}\n")
                    f.write(f"Message: {violation['message']}\n")
                    if violation['file']:
                        f.write(f"File: {violation['file']}\n")
                    f.write(f"Timestamp: {violation['timestamp']}\n")
            
            if self.warnings:
                f.write("\n\nWARNINGS\n")
                f.write("-"*80 + "\n")
                for warning in self.warnings:
                    f.write(f"\nType: {warning['type']}\n")
                    f.write(f"Message: {warning['message']}\n")
                    if warning['file']:
                        f.write(f"File: {warning['file']}\n")
                    f.write(f"Timestamp: {warning['timestamp']}\n")
            
            f.write("\n\nCOMPLIANCE STATUS\n")
            f.write("="*80 + "\n")
            if len(self.violations) == 0:
                f.write("✅ PASS - All privacy checks passed\n")
            else:
                f.write(f"❌ FAIL - {len(self.violations)} privacy violations found\n")
        
        print(f"✅ Report saved to: {output_path}")


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Privacy compliance audit for detection logs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Audit single log file
  python -m src.utils.privacy_audit --log-path logs/detections.json
  
  # Audit all logs in directory
  python -m src.utils.privacy_audit --log-dir logs/
  
  # Audit and save report
  python -m src.utils.privacy_audit \\
      --log-dir logs/ \\
      --report audit_report_$(date +%Y%m%d).txt
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--log-path",
        type=Path,
        help="Single log file to audit",
    )
    group.add_argument(
        "--log-dir",
        type=Path,
        help="Directory containing log files to audit",
    )
    
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output report file path (optional)",
    )
    
    return parser.parse_args()


def main():
    """Main audit function."""
    args = parse_arguments()
    
    auditor = PrivacyAudit()
    
    # Collect log files
    log_files = []
    if args.log_path:
        log_files = [args.log_path]
    elif args.log_dir:
        log_files = list(args.log_dir.glob("*.json"))
        if not log_files:
            print(f"❌ No JSON log files found in {args.log_dir}")
            return 1
    
    print(f"Found {len(log_files)} log file(s) to audit")
    
    # Audit each file
    all_passed = True
    for log_file in log_files:
        if not auditor.audit_log_file(log_file):
            all_passed = False
    
    # Print report
    auditor.print_report()
    
    # Save report if requested
    if args.report:
        auditor.save_report(args.report)
    
    # Exit code
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
