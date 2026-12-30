---
layout: default
---

## About

I am a master's student in the CAMe Lab at Inha University. I study computer architecture and the acceleration of homomorphic
encryption. This site is where I keep notes on that work.

Code: [github.com/os0906](https://github.com/os0906)

## Posts

{% for post in site.posts %}
- {{ post.date | date: "%Y-%m-%d" }}: [{{ post.title }}]({{ post.url | relative_url }})
{% endfor %}
