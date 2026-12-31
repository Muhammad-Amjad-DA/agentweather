set -e
if [ ! -f backup/status.json ] || [ ! -f backup/weather_raw.parquet ]; then
  echo "Backup is incomplete, not saving it"
  exit 1
fi
cd backup
rm -rf .git
git init -q -b data
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A
git commit -q -m "Backup $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" data
echo "Backup saved to the data branch"
