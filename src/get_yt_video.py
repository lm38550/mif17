import yt_dlp

def get_stream_url(video_url):
    ydl_opts = {
        'format': 'best[ext=mp4][height<=480]',  # MP4 480p (moins de JS requis)
        'quiet': True,
        'extract_flat': True,
        'js_runtimes': {
            'deno': {},  # Runtime par défaut
        },
        'remote_components': 'ejs:github',  # Active les scripts de résolution de défis
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
        return info['url']
