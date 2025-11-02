"""Privacy validation utilities for compliance checking.

Provides tools to validate data handling, check for PII, audit data flows,
and ensure compliance with privacy requirements.
"""

import re
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from datetime import datetime
from dataclasses import asdict

from ..models.entities import Frame, DetectionEvent, PersonDetection, HeldObject
from ..utils.logging import setup_logging

logger = setup_logging().logger


class PIIDetector:
    """Detects potential personally identifiable information."""
    
    # Common PII patterns
    PATTERNS = {
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'phone': r'\b(?:\+?1[-.\s]?)?(?:\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4})\b',
        'ssn': r'\b(?:\d{3}-?\d{2}-?\d{4})\b',
        'credit_card': r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        'ip_address': r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        'url': r'https?://(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:\w*))?)?',
        'file_path': r'(?:[a-zA-Z]:\\|/)(?:[^<>:"|?*\n\r]+[/\\])*[^<>:"|?*\n\r]*',
    }
    
    def __init__(self):
        """Initialize PII detector with compiled patterns."""
        self.compiled_patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in self.PATTERNS.items()
        }
    
    def scan_text(self, text: str) -> Dict[str, List[str]]:
        """Scan text for PII patterns.
        
        Args:
            text: Text to scan
            
        Returns:
            Dict: Found PII by category
        """
        found_pii = {}
        
        for category, pattern in self.compiled_patterns.items():
            matches = pattern.findall(text)
            if matches:
                found_pii[category] = matches
        
        return found_pii
    
    def scan_dict(self, data: Dict[str, Any]) -> Dict[str, List[Tuple[str, str]]]:
        """Scan dictionary for PII patterns.
        
        Args:
            data: Dictionary to scan
            
        Returns:
            Dict: Found PII by category with field names
        """
        found_pii = {}
        
        def _scan_recursive(obj: Any, path: str = ""):
            """Recursively scan nested structures."""
            if isinstance(obj, dict):
                for key, value in obj.items():
                    current_path = f"{path}.{key}" if path else key
                    _scan_recursive(value, current_path)
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    current_path = f"{path}[{i}]" if path else f"[{i}]"
                    _scan_recursive(item, current_path)
            elif isinstance(obj, str):
                pii_found = self.scan_text(obj)
                for category, matches in pii_found.items():
                    if category not in found_pii:
                        found_pii[category] = []
                    for match in matches:
                        found_pii[category].append((path, match))
        
        _scan_recursive(data)
        return found_pii


class DataFlowAuditor:
    """Audits data flows for privacy compliance."""
    
    def __init__(self):
        """Initialize data flow auditor."""
        self.data_flows: List[Dict[str, Any]] = []
        self.pii_detector = PIIDetector()
    
    def record_data_access(self, 
                          operation: str,
                          data_type: str,
                          source: str,
                          destination: Optional[str] = None,
                          metadata: Optional[Dict[str, Any]] = None):
        """Record a data access operation.
        
        Args:
            operation: Type of operation (read, write, process, transmit)
            data_type: Type of data being accessed
            source: Source of the data
            destination: Destination of the data (if applicable)
            metadata: Additional metadata
        """
        
        record = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'data_type': data_type,
            'source': source,
            'destination': destination,
            'metadata': metadata or {}
        }
        
        self.data_flows.append(record)
        logger.debug(f"Data flow recorded: {operation} {data_type} from {source}")
    
    def get_audit_trail(self) -> List[Dict[str, Any]]:
        """Get the complete audit trail."""
        return self.data_flows.copy()
    
    def get_flows_by_type(self, data_type: str) -> List[Dict[str, Any]]:
        """Get data flows for a specific data type."""
        return [flow for flow in self.data_flows if flow['data_type'] == data_type]
    
    def get_flows_by_operation(self, operation: str) -> List[Dict[str, Any]]:
        """Get data flows for a specific operation type."""
        return [flow for flow in self.data_flows if flow['operation'] == operation]
    
    def clear_audit_trail(self):
        """Clear the audit trail."""
        self.data_flows.clear()


class PrivacyValidator:
    """Main privacy validation and compliance checker."""
    
    def __init__(self):
        """Initialize privacy validator."""
        self.pii_detector = PIIDetector()
        self.auditor = DataFlowAuditor()
        
        # Privacy compliance rules
        self.rules = {
            'no_persistent_images': True,
            'no_face_storage': True,
            'anonymize_detections': True,
            'audit_data_access': True,
            'encrypt_logs': False,  # Optional for now
            'data_retention_days': 0,  # No retention by default
        }
    
    def validate_frame(self, frame: Frame) -> Dict[str, Any]:
        """Validate a Frame object for privacy compliance.
        
        Args:
            frame: Frame object to validate
            
        Returns:
            Dict: Validation results
        """
        
        issues = []
        warnings = []
        
        # Record data access
        self.auditor.record_data_access(
            operation='process',
            data_type='frame',
            source='video_capture',
            metadata={'timestamp': frame.timestamp, 'frame_number': frame.frame_number}
        )
        
        # Check if frame data is being persisted (Frame.image is in-memory only)
        # This is compliant as Frame.image is transient numpy array
        # The rule checks for actual persistence, not in-memory processing
        
        # Validate frame metadata
        frame_dict = asdict(frame)
        pii_found = self.pii_detector.scan_dict(frame_dict)
        
        if pii_found:
            for category, findings in pii_found.items():
                for field, value in findings:
                    warnings.append(f"Potential {category} PII found in field '{field}': {value}")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'pii_detected': pii_found,
            'compliance_score': self._calculate_compliance_score(issues, warnings)
        }
    
    def validate_detection_event(self, event: DetectionEvent) -> Dict[str, Any]:
        """Validate a DetectionEvent for privacy compliance.
        
        Args:
            event: DetectionEvent to validate
            
        Returns:
            Dict: Validation results
        """
        
        issues = []
        warnings = []
        
        # Record data access
        self.auditor.record_data_access(
            operation='process',
            data_type='detection_event',
            source='detection_pipeline',
            metadata={'event_id': event.event_id, 'timestamp': event.timestamp}
        )
        
        # Check detection anonymization
        if self.rules['anonymize_detections']:
            # Check if person detections contain identifying information
            for person in event.persons:
                if hasattr(person, 'face_embedding') and person.face_embedding is not None:
                    if self.rules['no_face_storage']:
                        issues.append(f"Person detection {person.person_id} contains face data")
                
                # Check for identifying attributes
                person_dict = asdict(person)
                pii_found = self.pii_detector.scan_dict(person_dict)
                if pii_found:
                    issues.append(f"Person detection {person.person_id} contains potential PII")
        
        # Validate held objects
        for person in event.persons:
            for obj in person.held_objects:
                obj_dict = asdict(obj)
                pii_found = self.pii_detector.scan_dict(obj_dict)
                if pii_found:
                    warnings.append(f"Held object {obj.object_id} contains potential PII")
        
        # Check overall event for PII
        event_dict = asdict(event)
        pii_found = self.pii_detector.scan_dict(event_dict)
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'pii_detected': pii_found,
            'compliance_score': self._calculate_compliance_score(issues, warnings)
        }
    
    def validate_log_entry(self, log_entry: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a log entry for privacy compliance.
        
        Args:
            log_entry: Log entry to validate
            
        Returns:
            Dict: Validation results
        """
        
        issues = []
        warnings = []
        
        # Scan for PII in logs
        pii_found = self.pii_detector.scan_dict(log_entry)
        
        if pii_found:
            for category, findings in pii_found.items():
                for field, value in findings:
                    if category in ['email', 'phone', 'ssn', 'credit_card']:
                        issues.append(f"Sensitive {category} PII found in log field '{field}'")
                    else:
                        warnings.append(f"Potential {category} PII found in log field '{field}'")
        
        # Check for structured data that might contain PII
        sensitive_fields = ['user_id', 'session_id', 'ip_address', 'device_id']
        for field in sensitive_fields:
            if field in log_entry and log_entry[field]:
                warnings.append(f"Potentially sensitive field '{field}' found in logs")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'pii_detected': pii_found,
            'compliance_score': self._calculate_compliance_score(issues, warnings)
        }
    
    def validate_file_persistence(self, file_path: str, data_type: str) -> Dict[str, Any]:
        """Validate file persistence against privacy rules.
        
        Args:
            file_path: Path to file being persisted
            data_type: Type of data being persisted
            
        Returns:
            Dict: Validation results
        """
        
        issues = []
        warnings = []
        
        # Record data access
        self.auditor.record_data_access(
            operation='write',
            data_type=data_type,
            source='application',
            destination=file_path
        )
        
        # Check against persistence rules
        if data_type == 'image' and self.rules['no_persistent_images']:
            issues.append(f"Image persistence not allowed: {file_path}")
        
        if data_type == 'face_data' and self.rules['no_face_storage']:
            issues.append(f"Face data storage not allowed: {file_path}")
        
        # Check file path for sensitive information
        path_pii = self.pii_detector.scan_text(file_path)
        if path_pii:
            warnings.append(f"File path may contain PII: {file_path}")
        
        # Check data retention policy
        if self.rules['data_retention_days'] == 0:
            warnings.append(f"Data retention policy violation: indefinite storage of {data_type}")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'file_path': file_path,
            'data_type': data_type,
            'compliance_score': self._calculate_compliance_score(issues, warnings)
        }
    
    def generate_privacy_report(self) -> Dict[str, Any]:
        """Generate a comprehensive privacy compliance report.
        
        Returns:
            Dict: Privacy compliance report
        """
        
        audit_trail = self.auditor.get_audit_trail()
        
        # Analyze data flows
        operations_summary = {}
        data_types_summary = {}
        
        for flow in audit_trail:
            op = flow['operation']
            dt = flow['data_type']
            
            operations_summary[op] = operations_summary.get(op, 0) + 1
            data_types_summary[dt] = data_types_summary.get(dt, 0) + 1
        
        # Check for compliance violations
        violations = []
        
        # Check for image persistence
        if self.rules['no_persistent_images']:
            image_writes = self.auditor.get_flows_by_operation('write')
            for flow in image_writes:
                if 'image' in flow['data_type'].lower():
                    violations.append(f"Image data written to {flow.get('destination', 'unknown')}")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'rules': self.rules.copy(),
            'audit_summary': {
                'total_operations': len(audit_trail),
                'operations_by_type': operations_summary,
                'data_types_processed': data_types_summary
            },
            'violations': violations,
            'compliance_status': 'COMPLIANT' if len(violations) == 0 else 'NON_COMPLIANT',
            'recommendations': self._generate_recommendations(violations),
            'audit_trail': audit_trail[-100:]  # Last 100 entries for review
        }
        
        return report
    
    def _calculate_compliance_score(self, issues: List[str], warnings: List[str]) -> float:
        """Calculate a compliance score based on issues and warnings.
        
        Args:
            issues: List of compliance issues
            warnings: List of compliance warnings
            
        Returns:
            float: Compliance score (0.0 to 1.0)
        """
        
        if len(issues) == 0 and len(warnings) == 0:
            return 1.0
        
        # Issues are weighted more heavily than warnings
        issue_penalty = len(issues) * 0.3
        warning_penalty = len(warnings) * 0.1
        
        total_penalty = min(issue_penalty + warning_penalty, 1.0)
        return max(0.0, 1.0 - total_penalty)
    
    def _generate_recommendations(self, violations: List[str]) -> List[str]:
        """Generate privacy compliance recommendations.
        
        Args:
            violations: List of compliance violations
            
        Returns:
            List: Recommendations for improving compliance
        """
        
        recommendations = []
        
        if not violations:
            recommendations.append("All privacy rules are being followed correctly.")
            return recommendations
        
        # Analyze violation patterns
        if any('image' in v.lower() for v in violations):
            recommendations.append("Consider implementing automatic image deletion after processing.")
            recommendations.append("Use in-memory processing only for image data.")
        
        if any('face' in v.lower() for v in violations):
            recommendations.append("Remove face detection or implement face anonymization.")
            recommendations.append("Use pose keypoints instead of face landmarks.")
        
        if any('pii' in v.lower() for v in violations):
            recommendations.append("Implement data anonymization before logging.")
            recommendations.append("Review data collection practices to minimize PII exposure.")
        
        recommendations.append("Enable audit logging for all data operations.")
        recommendations.append("Implement data retention policies with automatic cleanup.")
        
        return recommendations


# Global privacy validator instance
_privacy_validator: Optional[PrivacyValidator] = None


def get_privacy_validator() -> PrivacyValidator:
    """Get global privacy validator instance.
    
    Returns:
        PrivacyValidator: Global privacy validator
    """
    global _privacy_validator
    
    if _privacy_validator is None:
        _privacy_validator = PrivacyValidator()
    
    return _privacy_validator


def validate_privacy_compliance(data: Any, data_type: str) -> Dict[str, Any]:
    """Convenience function for privacy validation.
    
    Args:
        data: Data to validate
        data_type: Type of data
        
    Returns:
        Dict: Validation results
    """
    
    validator = get_privacy_validator()
    
    if data_type == 'frame' and isinstance(data, Frame):
        return validator.validate_frame(data)
    elif data_type == 'detection_event' and isinstance(data, DetectionEvent):
        return validator.validate_detection_event(data)
    elif data_type == 'log_entry' and isinstance(data, dict):
        return validator.validate_log_entry(data)
    else:
        return {
            'valid': False,
            'issues': [f"Unsupported data type for validation: {data_type}"],
            'warnings': [],
            'pii_detected': {},
            'compliance_score': 0.0
        }


def export_privacy_report(output_path: str) -> bool:
    """Export privacy compliance report to file.
    
    Args:
        output_path: Path to save the report
        
    Returns:
        bool: Success status
    """
    
    try:
        validator = get_privacy_validator()
        report = validator.generate_privacy_report()
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Privacy report exported to: {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to export privacy report: {e}")
        return False
