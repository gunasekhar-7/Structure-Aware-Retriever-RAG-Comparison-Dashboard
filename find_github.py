import os

# Search for GitHub URLs in the project
for root, dirs, files in os.walk('.'):
    for f in files:
        if f.endswith('.md') or f.endswith('.py') or f.endswith('.yml'):
            path = os.path.join(root, f)
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    content = fh.read()
                    if 'github.com' in content or 'your-username' in content:
                        print(f'{path}:')
                        lines = content.split('\n')
                        for i, line in enumerate(lines, 1):
                            lower = line.lower()
                            if 'github' in lower or 'your-username' in lower:
                                print(f'  {i}: {line.strip()}')
            except Exception as e:
                print(f'{path}: ERROR - {e}')