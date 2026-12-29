# CloudSecRAG V2.5 on AWS

This optional deployment puts the static demo on a public CloudFront URL. Visitors can read the entire page and its embedded data, including saved examples. Custom searches run in the browser. Live generation stays in the separate local application. This stack contains no model endpoint, credentials, logs, model weights or review uploads.

## Preview offline

Run these commands at the project root with the V2.5 Python environment active. The release archive already contains `reports/runs/v25/site`. To build a site from a source checkout, first export the standalone app and run `python scripts/bundle_v25.py` with a fresh output directory.

```bash
python scripts/plan_aws_v25.py
python -m pytest -q tests/test_v25_aws.py
```

The [planner](../scripts/plan_aws_v25.py) never calls AWS. It accepts exactly `index.html` and `_headers`, rejects symlinks, regenerates both files from the offline application, and checks the bytes. Its JSON output identifies the template, the one upload key, the checksum, the cache settings and the two invalidation paths. `--site` accepts an alternate build directory. `--checksum` performs the same checks and prints the Base64 digest for S3. Review the page and the embedded data before publishing. A matching digest establishes which build you have, but cannot determine whether its contents are suitable for public release.

The [CloudFormation template](../infra/aws-v25/site.json) was checked offline using `cfn-lint` 1.64.0. To repeat that check with a separate lint environment, run `cfn-lint -r us-east-1 -t infra/aws-v25/site.json`. The lint and local tests do not verify a live AWS deployment, permissions, account quotas or charges.

## What the stack creates

- CloudFront serves the default CloudFront host name and [redirects HTTP to HTTPS](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/using-https-viewers-to-cloudfront.html). Only GET and HEAD are enabled.
- A new S3 bucket has all four public access blocks, bucket-owner-enforced ownership and server-side encryption. Its [origin access control](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/private-content-restricting-access-to-s3.html) signs requests to the regional S3 API endpoint. The bucket policy grants the CloudFront service principal read access to `index.html` only from this distribution ARN.
- A [response headers policy](https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-cloudfront-responseheaderspolicy.html) blocks framing and background connections and supplies the other browser protections. The script and style hashes travel inside `index.html`, so a new build does not require updating the CloudFront policy. `_headers` stays local.
- The [managed cache policy](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/using-managed-cache-policies.html) uses compressed responses. The upload sets [separate browser and shared-cache lifetimes](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/Expiration.html) of zero and 300 seconds. An explicit invalidation refreshes both ways to reach the page.

## Create the stack when ready to publish

The following Bash commands are for a later, authorized release. They create real resources and can incur [CloudFront charges](https://aws.amazon.com/cloudfront/pricing/), [S3 charges](https://aws.amazon.com/s3/pricing/) and [invalidation fees](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/PayingForInvalidation.html). Use an AWS CLI v2 profile authorized for this dedicated stack, inspect the selected account and choose a budget before creating resources. The example uses `us-east-1` in the standard AWS partition. Keep the shell variables for the release and record the returned stack ID for later updates or cleanup.

```bash
set -euo pipefail
export AWS_PAGER=''
region=us-east-1
site=reports/runs/v25/site
python scripts/plan_aws_v25.py --site "$site"
aws sts get-caller-identity
```

After checking the account, [create a dedicated stack](https://docs.aws.amazon.com/cli/latest/reference/cloudformation/create-stack.html). If the name is already in use, stop and inspect the existing stack. This example makes no changes to an existing stack.

```bash
stack_id=$(aws cloudformation create-stack --region "$region" \
  --stack-name cloudsecrag-v25-site \
  --template-body file://infra/aws-v25/site.json --query StackId --output text)
printf 'Save this stack ID: %s\n' "$stack_id"
aws cloudformation wait stack-create-complete --region "$region" --stack-name "$stack_id"
```

## Publish the checked page or replace it

For later releases, set `stack_id` to the recorded full ARN, set `region` and `site` as above, and retain `set -euo pipefail`. Run the following in the same shell. Resolve the [stack outputs](https://docs.aws.amazon.com/cli/latest/reference/cloudformation/describe-stacks.html) from that ARN so the destination stays tied to the original deployment.

```bash
cloudsecrag_stack_output() {
  aws cloudformation describe-stacks --region "$region" --stack-name "$stack_id" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text
}
owner=$(aws sts get-caller-identity --query Account --output text)
[[ "$stack_id" == "arn:aws:cloudformation:$region:$owner:stack/cloudsecrag-v25-site/"* ]]
bucket=$(cloudsecrag_stack_output SiteBucketName)
distribution=$(cloudsecrag_stack_output DistributionId)
url=$(cloudsecrag_stack_output SiteUrl)
printf '%s\n' "$bucket" "$distribution" "$url"
```

The [S3 upload](https://docs.aws.amazon.com/cli/latest/reference/s3api/put-object.html) writes exactly one object and passes the verified checksum. An existing `index.html` will be replaced. Keep a copy of the prior verified release for rollback. Never sync a project or a reports directory into the bucket.

```bash
checksum=$(python scripts/plan_aws_v25.py --site "$site" --checksum)
aws s3api put-object --region "$region" --expected-bucket-owner "$owner" \
  --bucket "$bucket" --key index.html --body "$site/index.html" \
  --content-type 'text/html; charset=utf-8' \
  --cache-control 'public, max-age=0, s-maxage=300, must-revalidate' \
  --checksum-algorithm SHA256 --checksum-sha256 "$checksum"
invalidation=$(aws cloudfront create-invalidation --distribution-id "$distribution" \
  --paths '/' '/index.html' --query Invalidation.Id --output text)
aws cloudfront wait invalidation-completed --distribution-id "$distribution" --id "$invalidation"
```

After [invalidation](https://docs.aws.amazon.com/cli/latest/reference/cloudfront/create-invalidation.html), compare both responses byte for byte and inspect the HTTPS response headers. Check that the anonymous regional S3 request is denied with HTTP 403. Open the CloudFront URL and try a custom search and a saved citation. If a waiter times out, inspect the existing operation before retrying it.

```bash
curl -fsSI "$url/"
curl -fsS --compressed "$url/" | cmp "$site/index.html" -
curl -fsS --compressed "$url/index.html" | cmp "$site/index.html" -
curl -sSI "https://$bucket.s3.$region.amazonaws.com/index.html"
```

For rollback, return to the previous project release and its matching site directory and repeat the upload and invalidation. The planner deliberately rejects a page from a different release.

## Remove this deployment

These commands are destructive. Use only the recorded stack ARN and its outputs from the previous step. First check the stack identity and list the bucket contents. Stop if it contains anything unexpected.

```bash
aws cloudformation describe-stacks --region "$region" --stack-name "$stack_id" \
  --query 'Stacks[0].[StackId,Outputs]'
aws s3api list-objects-v2 --region "$region" --expected-bucket-owner "$owner" --bucket "$bucket"
```

The [bucket must be empty for deletion](https://docs.aws.amazon.com/AWSCloudFormation/latest/TemplateReference/aws-resource-s3-bucket.html). Remove only the published page and [delete the dedicated stack](https://docs.aws.amazon.com/cli/latest/reference/cloudformation/delete-stack.html). If a deployment failed before publishing, skip the object deletion when the bucket is empty.

```bash
aws s3api delete-object --region "$region" --expected-bucket-owner "$owner" \
  --bucket "$bucket" --key index.html
aws cloudformation delete-stack --region "$region" --stack-name "$stack_id"
aws cloudformation wait stack-delete-complete --region "$region" --stack-name "$stack_id"
```
