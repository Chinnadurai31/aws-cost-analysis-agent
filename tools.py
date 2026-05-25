"""AWS API call functions for cost analysis using boto3."""
import json
from typing import Any, Dict

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

from config import (
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    AWS_SESSION_TOKEN,
    LAST_30_DAYS_START,
    NEXT_30_DAYS_END,
    PREV_30_DAYS_END,
    PREV_30_DAYS_START,
    TODAY_STR,
)


def _make_client(service: str, region: str = "us-east-1") -> Any:
    """Create a boto3 client with explicit credentials if provided."""
    kwargs: Dict[str, Any] = {"region_name": region}
    if AWS_ACCESS_KEY_ID:
        kwargs["aws_access_key_id"] = AWS_ACCESS_KEY_ID
    if AWS_SECRET_ACCESS_KEY:
        kwargs["aws_secret_access_key"] = AWS_SECRET_ACCESS_KEY
    if AWS_SESSION_TOKEN:
        kwargs["aws_session_token"] = AWS_SESSION_TOKEN
    return boto3.client(service, **kwargs)


def _access_denied_response(service: str, error: ClientError) -> Dict[str, Any]:
    return {
        "status": "access_denied",
        "service": service,
        "message": str(error),
        "note": "This API may require AWS Business/Enterprise Support or specific IAM permissions.",
    }


def _error_response(service: str, error: Exception) -> Dict[str, Any]:
    return {"status": "error", "service": service, "message": str(error)}


def validate_aws_session() -> Dict[str, Any]:
    """Validate AWS credentials by calling STS GetCallerIdentity."""
    try:
        sts = _make_client("sts", region=AWS_REGION)
        identity = sts.get_caller_identity()
        return {
            "status": "success",
            "account_id": identity.get("Account"),
            "user_arn": identity.get("Arn"),
            "user_id": identity.get("UserId"),
        }
    except (ClientError, NoCredentialsError) as e:
        return _error_response("sts", e)


def get_cost_and_usage(period: str = "current") -> Dict[str, Any]:
    """
    Retrieve cost and usage grouped by service.

    Args:
        period: "current" for last 30 days, "previous" for the 30 days before that.
    """
    try:
        ce = _make_client("ce")
        if period == "previous":
            start, end = PREV_30_DAYS_START, PREV_30_DAYS_END
        else:
            start, end = LAST_30_DAYS_START, TODAY_STR

        response = ce.get_cost_and_usage(
            TimePeriod={"Start": start, "End": end},
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
            GroupBy=[{"Type": "DIMENSION", "Key": "SERVICE"}],
        )
        return {
            "status": "success",
            "period": period,
            "start": start,
            "end": end,
            "results": response.get("ResultsByTime", []),
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "UnauthorizedException"):
            return _access_denied_response("cost-explorer", e)
        return _error_response("cost-explorer", e)


def get_cost_forecast() -> Dict[str, Any]:
    """Retrieve a 30-day cost forecast using the UNBLENDED_COST metric."""
    try:
        ce = _make_client("ce")
        response = ce.get_cost_forecast(
            TimePeriod={"Start": TODAY_STR, "End": NEXT_30_DAYS_END},
            Metric="UNBLENDED_COST",
            Granularity="MONTHLY",
        )
        return {
            "status": "success",
            "total": response.get("Total", {}),
            "forecast_results": response.get("ForecastResultsByTime", []),
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "UnauthorizedException"):
            return _access_denied_response("cost-explorer-forecast", e)
        return _error_response("cost-explorer-forecast", e)


def get_rightsizing_recommendations() -> Dict[str, Any]:
    """Get EC2 rightsizing recommendations from Cost Explorer."""
    try:
        ce = _make_client("ce")
        response = ce.get_rightsizing_recommendation(
            Service="AmazonEC2",
            Configuration={
                "RecommendationTarget": "CROSS_INSTANCE_FAMILY",
                "BenefitsConsidered": True,
            },
        )
        return {
            "status": "success",
            "summary": response.get("Summary", {}),
            "recommendations": response.get("RightsizingRecommendations", [])[:10],
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "UnauthorizedException"):
            return _access_denied_response("rightsizing", e)
        return _error_response("rightsizing", e)


def get_savings_plans_recommendations() -> Dict[str, Any]:
    """Get Savings Plans purchase recommendations."""
    try:
        ce = _make_client("ce")
        response = ce.get_savings_plans_purchase_recommendation(
            SavingsPlansType="COMPUTE_SP",
            TermInYears="ONE_YEAR",
            PaymentOption="NO_UPFRONT",
            LookbackPeriodInDays="THIRTY_DAYS",
        )
        metadata = response.get("Metadata", {})
        recs = response.get("SavingsPlansPurchaseRecommendation", {})
        return {
            "status": "success",
            "metadata": metadata,
            "summary": recs.get("SavingsPlansPurchaseRecommendationSummary", {}),
            "recommendations": recs.get("SavingsPlansPurchaseRecommendationDetails", [])[:5],
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "UnauthorizedException"):
            return _access_denied_response("savings-plans", e)
        return _error_response("savings-plans", e)


def get_reservation_recommendations() -> Dict[str, Any]:
    """Get Reserved Instance purchase recommendations for EC2."""
    try:
        ce = _make_client("ce")
        response = ce.get_reservation_purchase_recommendation(
            Service="Amazon EC2",
            LookbackPeriodInDays="THIRTY_DAYS",
            TermInYears="ONE_YEAR",
            PaymentOption="NO_UPFRONT",
        )
        return {
            "status": "success",
            "metadata": response.get("Metadata", {}),
            "summary": response.get("Summary", {}),
            "recommendations": response.get("Recommendations", [])[:5],
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "UnauthorizedException"):
            return _access_denied_response("reservation-recommendations", e)
        return _error_response("reservation-recommendations", e)


def get_trusted_advisor_cost_checks() -> Dict[str, Any]:
    """
    Retrieve Trusted Advisor cost-optimisation checks.
    Requires AWS Business or Enterprise Support plan.
    """
    try:
        # Support API is only available in us-east-1
        support = _make_client("support", region="us-east-1")
        checks_response = support.describe_trusted_advisor_checks(language="en")
        checks = checks_response.get("checks", [])

        cost_checks = [c for c in checks if c.get("category") == "cost_optimizing"]

        results = []
        for check in cost_checks[:10]:
            try:
                result = support.describe_trusted_advisor_check_result(
                    checkId=check["id"], language="en"
                )
                results.append(
                    {
                        "check_id": check["id"],
                        "name": check["name"],
                        "description": check["description"],
                        "result": result.get("result", {}),
                    }
                )
            except ClientError:
                pass

        return {"status": "success", "cost_checks": results}
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in (
            "SubscriptionRequiredException",
            "AccessDeniedException",
            "UnauthorizedException",
        ):
            return _access_denied_response("trusted-advisor", e)
        return _error_response("trusted-advisor", e)


def get_compute_optimizer_ec2_recommendations() -> Dict[str, Any]:
    """Get EC2 instance recommendations from AWS Compute Optimizer."""
    try:
        co = _make_client("compute-optimizer", region=AWS_REGION)
        response = co.get_ec2_instance_recommendations(maxResults=20)
        return {
            "status": "success",
            "recommendations": response.get("instanceRecommendations", []),
            "errors": response.get("errors", []),
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "OptInRequiredException"):
            return _access_denied_response("compute-optimizer-ec2", e)
        return _error_response("compute-optimizer-ec2", e)


def get_compute_optimizer_lambda_recommendations() -> Dict[str, Any]:
    """Get Lambda function recommendations from AWS Compute Optimizer."""
    try:
        co = _make_client("compute-optimizer", region=AWS_REGION)
        response = co.get_lambda_function_recommendations(maxResults=20)
        return {
            "status": "success",
            "recommendations": response.get("lambdaFunctionRecommendations", []),
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "OptInRequiredException"):
            return _access_denied_response("compute-optimizer-lambda", e)
        return _error_response("compute-optimizer-lambda", e)


def get_compute_optimizer_ebs_recommendations() -> Dict[str, Any]:
    """Get EBS volume recommendations from AWS Compute Optimizer."""
    try:
        co = _make_client("compute-optimizer", region=AWS_REGION)
        response = co.get_ebs_volume_recommendations(maxResults=20)
        return {
            "status": "success",
            "recommendations": response.get("volumeRecommendations", []),
        }
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("AccessDeniedException", "OptInRequiredException"):
            return _access_denied_response("compute-optimizer-ebs", e)
        return _error_response("compute-optimizer-ebs", e)
