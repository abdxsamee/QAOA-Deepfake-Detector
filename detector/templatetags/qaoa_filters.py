from django import template
register = template.Library()
@register.filter
def lookup(mapping, key):
    return mapping.get(str(key), mapping.get(key, 0)) if isinstance(mapping, dict) else 0
